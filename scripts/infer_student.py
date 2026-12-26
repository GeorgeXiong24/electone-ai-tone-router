"""Run 1-shot inference with pretrained Student Model on a song and write .json + .md report."""
import argparse
import copy
import json
import os
import shutil
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_paths  # noqa: E402
import stem_cleaner  # noqa: E402
import audio_features as af  # noqa: E402
import student_model as sm  # noqa: E402
import voice_config_schema as vcs  # noqa: E402
import perceptual_eval as pe  # noqa: E402


def resolve_default_checkpoint():
    """Pick the newest available Student checkpoint in workspace/ai_trainer/models/."""
    mdir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models")
    for name in ("student_v11.pt", "student_v10.pt", "student_v9.pt", "student_v8.pt", "student_v7.pt", "student_phase13.pt", "student_phase12.pt"):
        p = os.path.join(mdir, name)
        if os.path.isfile(p):
            return p
    return os.path.join(mdir, "student_v11.pt")


DEFAULT_CKPT = resolve_default_checkpoint()
DEFAULT_METRICS = DEFAULT_CKPT.replace(".pt", "_metrics.json")


def _stem_activity(path):
    """Return (rms_dbfs, loud_active_pct) where loud_active_pct is % of frames > -30 dBFS."""
    import soundfile as sf
    y, _sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    rms_dbfs = round(20.0 * float(np.log10(rms)), 2)

    frame_len, hop = 2048, 512
    if len(y) < frame_len:
        loud_pct = 100.0 if rms_dbfs > -30.0 else 0.0
        return rms_dbfs, loud_pct
    n_frames = (len(y) - frame_len) // hop + 1
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop][:n_frames]
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12
    f_db = 20.0 * np.log10(f_rms)
    loud_pct = round(float(np.mean(f_db > -30.0) * 100.0), 1)
    return rms_dbfs, loud_pct


def _envelope_corr(path_a, path_b, sr=11025):
    """Fast frame-wise RMS envelope correlation between two stems (for cross-stem bleed detection)."""
    try:
        import librosa
        ya, _ = librosa.load(path_a, sr=sr, mono=True, duration=30.0)
        yb, _ = librosa.load(path_b, sr=sr, mono=True, duration=30.0)
        n = min(len(ya), len(yb))
        if n < 2048:
            return 0.0
        ea = librosa.feature.rms(y=ya[:n], frame_length=1024, hop_length=512)[0]
        eb = librosa.feature.rms(y=yb[:n], frame_length=1024, hop_length=512)[0]
        if np.std(ea) < 1e-9 or np.std(eb) < 1e-9:
            return 0.0
        return float(np.corrcoef(ea, eb)[0, 1])
    except Exception:
        return 0.0


def _find_stem(stem_dir, name):
    for ext in (".flac", ".wav"):
        cand = os.path.join(stem_dir, f"{name}{ext}")
        if os.path.isfile(cand):
            return cand
    return None


def detect_cross_stem_bleed(stem_paths, stem_stats, use_clap=True):
    """Identify secondary Demucs/BS-RoFormer bleed stems (e.g. piano/EP leaking into `other` or `guitar`).

    Uses level gap + activity ratio + CLAP timbre similarity (two stems with the same timbre
    where one is significantly quieter/less active indicate splitter leakage rather than two
    independent instruments). Returns `stem_name -> bleed_reason`.
    """
    bleed = {}
    active = {
        s: st for s, st in stem_stats.items()
        if s in ("guitar", "piano", "bass", "other")
        and st["rms_dbfs"] > -32.0 and st["loud_active_pct"] >= 10.0
    }
    if len(active) <= 1:
        return bleed

    def _sim(a, b):
        if not use_clap:
            return 0.0
        try:
            import clap_scorer as cs
            v = cs.clap_audio_similarity(stem_paths[a], stem_paths[b])
            return float(v) if v is not None else 0.0
        except Exception:
            return 0.0

    # 1. Check `other` against stronger `piano` or `guitar`
    if "other" in active:
        o_rms = active["other"]["rms_dbfs"]
        o_loud = active["other"]["loud_active_pct"]
        for primary in ("piano", "guitar"):
            if primary not in active:
                continue
            p_rms = active[primary]["rms_dbfs"]
            p_loud = active[primary]["loud_active_pct"]
            diff_db = p_rms - o_rms
            if diff_db >= 9.0:
                bleed["other"] = f"cross_bleed_of_{primary} (-{diff_db:.1f}dB)"
                break
            if diff_db >= 2.5:
                sim = _sim("other", primary)
                if sim >= 0.62 or (diff_db >= 4.5 and o_loud <= 0.90 * p_loud and sim >= 0.40):
                    bleed["other"] = f"cross_bleed_of_{primary} (-{diff_db:.1f}dB, clap={sim:.2f})"
                    break

    # 2. Check `guitar` against stronger `piano`, `other`, or `bass`
    if "guitar" in active:
        g_rms = active["guitar"]["rms_dbfs"]
        g_loud = active["guitar"]["loud_active_pct"]
        for primary in ("piano", "other", "bass"):
            if primary not in active or primary in bleed:
                continue
            p_rms = active[primary]["rms_dbfs"]
            p_loud = active[primary]["loud_active_pct"]
            diff_db = p_rms - g_rms
            if diff_db >= 10.0:
                bleed["guitar"] = f"cross_bleed_of_{primary} (-{diff_db:.1f}dB)"
                break
            if diff_db >= 2.5 and g_loud < 0.72 * p_loud:
                sim = _sim("guitar", primary)
                if sim >= 0.60 or (diff_db >= 6.0 and sim >= 0.48):
                    bleed["guitar"] = f"cross_bleed_of_{primary} (-{diff_db:.1f}dB, clap={sim:.2f})"
                    break

    return bleed


def assign_song_keyboards(active_stems, stem_stats):
    """Song-level unique 3-keyboard arbitration (right / left / pedal).

    Guarantees `right`, `left`, and `pedal` never collide when both `piano` and `other`
    are genuinely active (e.g. solo violin/sax over piano accompaniment).
    """
    kb_assign = {}
    if "bass" in active_stems:
        kb_assign["bass"] = "pedal"

    has_other = "other" in active_stems
    has_piano = "piano" in active_stems
    has_guitar = "guitar" in active_stems

    if has_other and has_piano:
        # Solo/melodic `other` leads on Upper (right); chordal `piano` accompanies on Lower (left)
        kb_assign["other"] = "right"
        if has_guitar:
            # Keep the stronger accompaniment on `left`; tag secondary as `left_layer`
            if stem_stats["piano"]["rms_dbfs"] >= stem_stats["guitar"]["rms_dbfs"]:
                kb_assign["piano"] = "left"
                kb_assign["guitar"] = "left_layer"
            else:
                kb_assign["guitar"] = "left"
                kb_assign["piano"] = "left_layer"
        else:
            kb_assign["piano"] = "left"
    elif has_other:
        kb_assign["other"] = "right"
        if has_guitar:
            kb_assign["guitar"] = "left"
    elif has_piano:
        kb_assign["piano"] = "right"
        if has_guitar:
            kb_assign["guitar"] = "left"
    elif has_guitar:
        kb_assign["guitar"] = "left"

    return kb_assign


def _extract_tta_inputs(cleaned_wav, feat_mean, feat_std, kb_model, use_clap,
                        n_win=3, use_mert=False, clap_variant="unfused", use_dual_clap=False):
    """Extract up to `n_win` loudest non-overlapping 4.5s Student input vectors (TTA)."""
    import librosa
    y, sr = librosa.load(cleaned_wav, sr=22050, mono=True)
    win = int(4.5 * sr)
    if len(y) <= win or n_win <= 1:
        segs = [y]
    else:
        hop = int(2.0 * sr)
        cands = []
        for i in range(0, len(y) - win + 1, hop):
            rms = float(np.sqrt(np.mean(y[i:i + win] ** 2)))
            cands.append((rms, i))
        cands.sort(reverse=True)
        chosen = []
        for _rms, i in cands:
            if all(abs(i - j) >= win // 2 for j in chosen):
                chosen.append(i)
            if len(chosen) >= n_win:
                break
        if not chosen:
            chosen = [0]
        segs = [y[i:i + win] for i in chosen]

    kb_oh = sm.KB_TO_OH[kb_model]
    rows = []
    for seg in segs:
        feat = af.extract_features(seg, sr=sr)
        x_norm = (feat - feat_mean) / feat_std
        parts = [x_norm]
        if use_clap:
            import clap_scorer
            c_emb = clap_scorer.audio_embedding(seg.astype(np.float32), sr=sr, variant=clap_variant)
            if c_emb is None:
                c_emb = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            parts.append(c_emb)
            if use_dual_clap:
                cu_emb = clap_scorer.audio_embedding(seg.astype(np.float32), sr=sr, variant="unfused")
                if cu_emb is None:
                    cu_emb = np.zeros(sm.CLAP_DIM, dtype=np.float32)
                parts.append(cu_emb)
        if use_mert:
            import mert_encoder
            m_layers = mert_encoder.layer_embeddings(seg.astype(np.float32), sr=sr)
            if m_layers is None:
                m_layers = np.zeros((sm.MERT_LAYERS, sm.MERT_DIM), dtype=np.float32)
            parts.append(m_layers.reshape(-1))
        parts.append(kb_oh)
        rows.append(np.concatenate(parts).astype(np.float32))
    return np.stack(rows, axis=0)


def run_inference(song, ckpt_path=None, report_prefix="v10",
                  clap_verify_other=True, polish=True, polish_evals=8,
                  cross_bleed_gate=True, tta_windows=3):
    import teacher_loop as tl
    ckpt_path = ckpt_path or resolve_default_checkpoint()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_mean = ckpt["feat_mean"]
    feat_std = ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]

    arch = ckpt.get("arch", "v8")
    use_clap = bool(ckpt.get("use_clap", False))
    use_dual_clap = bool(ckpt.get("use_dual_clap", False) or arch == "v10_mert_biquad")
    use_mert = bool(ckpt.get("use_mert", False) or arch == "v10_mert_biquad")
    clap_variant = str(ckpt.get("clap_variant", "unfused"))
    residual_params = bool(ckpt.get("residual_params", False) or arch in ("v9_decoupled", "v10_mert_biquad"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.build_student_from_ckpt(ckpt, device=device)

    stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
    if not os.path.isdir(stem_dir):
        raise FileNotFoundError(f"Stem directory not found: {stem_dir}")

    slug = tone_paths.song_slug(song)
    report_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", slug)
    sub_base = report_dir if report_prefix == "phase12" else os.path.join(report_dir, report_prefix)
    if os.path.isdir(sub_base):
        for item in os.listdir(sub_base):
            p = os.path.join(sub_base, item)
            if os.path.isdir(p) and item not in ("phase13", "v7", "v8", "v9", "v10"):
                shutil.rmtree(p, ignore_errors=True)
    os.makedirs(sub_base, exist_ok=True)

    stem_inventory = []
    results = []
    assigned_keyboards = set()

    # 1. Scan vocals + all 4 instrument stems first (song-level view)
    vocals_path = _find_stem(stem_dir, "vocals")
    vocals_active = False
    v_rms, v_loud = -90.0, 0.0
    if vocals_path:
        v_rms, v_loud = _stem_activity(vocals_path)
        vocals_active = v_rms > -30.0
        stem_inventory.append({
            "stem": "vocals",
            "rms_dbfs": v_rms,
            "loud_active_pct": v_loud,
            "status": "vocal_melody" if vocals_active else "quiet",
            "keyboard": "right (prior->piano)" if vocals_active else "-",
        })

    stem_paths = {}
    stem_stats = {}
    for stem in ("guitar", "piano", "bass", "other"):
        src_path = _find_stem(stem_dir, stem)
        if not src_path:
            continue
        rms_db, loud_pct = _stem_activity(src_path)
        stem_paths[stem] = src_path
        stem_stats[stem] = {"rms_dbfs": rms_db, "loud_active_pct": loud_pct}

    # 2. Cross-stem Demucs residual bleed gate
    bleed_map = detect_cross_stem_bleed(stem_paths, stem_stats) if cross_bleed_gate else {}

    active_stems = []
    for stem in ("guitar", "piano", "bass", "other"):
        if stem not in stem_stats:
            continue
        rms_db = stem_stats[stem]["rms_dbfs"]
        loud_pct = stem_stats[stem]["loud_active_pct"]
        if rms_db < -45.0:
            stem_inventory.append({
                "stem": stem, "rms_dbfs": rms_db, "loud_active_pct": loud_pct,
                "status": "skipped_empty", "keyboard": "-",
            })
            continue
        if rms_db <= -32.0 or loud_pct < 10.0:
            stem_inventory.append({
                "stem": stem, "rms_dbfs": rms_db, "loud_active_pct": loud_pct,
                "status": "skipped_residue", "keyboard": "-",
            })
            continue
        if stem in bleed_map:
            stem_inventory.append({
                "stem": stem, "rms_dbfs": rms_db, "loud_active_pct": loud_pct,
                "status": f"skipped_cross_bleed ({bleed_map[stem]})", "keyboard": "-",
            })
            continue
        active_stems.append(stem)

    # 3. Song-level unique 3-keyboard assignment
    kb_assign = assign_song_keyboards(active_stems, stem_stats)
    # Solo guitar fallback: if only guitar is active and vocals are inactive, allow right-hand assignment?
    # Keep guitar kb_oh as "left" for model input compatibility, while recording assigned manual cleanly.

    for stem in active_stems:
        rms_db = stem_stats[stem]["rms_dbfs"]
        loud_pct = stem_stats[stem]["loud_active_pct"]
        kb = kb_assign[stem]
        kb_model = "left" if kb == "left_layer" else kb
        assigned_keyboards.add(kb)
        stem_inventory.append({
            "stem": stem, "rms_dbfs": rms_db, "loud_active_pct": loud_pct,
            "status": "active", "keyboard": kb,
        })

        out_sub = os.path.join(sub_base, stem)
        os.makedirs(out_sub, exist_ok=True)

        clean_rep = stem_cleaner.clean_stem(
            stem_dir, stem, out_dir=os.path.join(out_sub, "cleaned"), song_name=song
        )
        cleaned_wav = clean_rep["cleaned_wav"]

        t_inf0 = time.perf_counter()
        is_v10_plus = arch in ("v10_mert_biquad", "v11_mert_biquad")
        n_tta = max(1, int(tta_windows)) if arch in ("v9_decoupled", "v10_mert_biquad", "v11_mert_biquad") else 1
        x_batch = _extract_tta_inputs(
            cleaned_wav, feat_mean, feat_std, kb_model, use_clap,
            n_win=n_tta, use_mert=use_mert, clap_variant=clap_variant, use_dual_clap=use_dual_clap,
        )
        with torch.no_grad():
            xt = torch.from_numpy(x_batch).to(device)
            s_log, p_pred = model(xt)
            mean_log = s_log.mean(dim=0, keepdim=True)
            probs = torch.softmax(mean_log, dim=1).squeeze(0).cpu().numpy()
            if is_v10_plus and len(xt) > 1:
                w_p = torch.tensor([0.60, 0.20, 0.20], device=device)[:len(xt)].view(-1, 1)
                w_p = w_p / w_p.sum()
                p_vec = (w_p * p_pred).sum(dim=0).cpu().numpy()
            else:
                p_vec = p_pred.mean(dim=0).cpu().numpy()
        infer_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)

        # Soft stem routing: normal stem constraint + high-confidence out-of-stem rescue
        # (prevents BS-RoFormer misrouted organ/flute in `guitar` from being hard-masked out)
        ov_p, ov_r = (0.42, 1.75) if is_v10_plus else (0.65, 2.8)
        cand_list, masked_probs, rescue_triggered, raw_top_seed = sm.resolve_stem_candidates(
            stem, probs, seed_vocab=seed_vocab, override_prob=ov_p, override_ratio=ov_r,
        )
        allowed = set(cand_list)

        top3_idx = np.argsort(masked_probs)[::-1][:3]
        top3 = [
            {"seed": seed_vocab[int(i)], "prob": round(float(masked_probs[int(i)]), 4)}
            for i in top3_idx if masked_probs[int(i)] > 0.0
        ]
        pred_seed = top3[0]["seed"]
        routing_note = (
            f"student_rescue ({pred_seed}, {top3[0]['prob']*100:.1f}%)"
            if rescue_triggered
            else f"student_model ({pred_seed}, {top3[0]['prob']*100:.1f}%)"
        )

        # Offline audio-to-audio seed verification:
        #   - On `other` stems when Student confidence isn't already overwhelming (< 0.85)
        #   - On `guitar`/`piano` whenever out-of-stem rescue triggers OR top-1 confidence is ambiguous
        top1_p = top3[0]["prob"]
        top2_p = top3[1]["prob"] if len(top3) > 1 else 0.0
        need_verify = (
            clap_verify_other
            and len(allowed) > 1
            and (
                (stem == "other" and (not is_v10_plus or top1_p < 0.85 or (top1_p - top2_p) < 0.35))
                or rescue_triggered
                or (stem in ("piano", "guitar") and (top1_p < 0.80 or (top1_p - top2_p) < 0.30))
            )
        )
        if need_verify:
            try:
                import clap_scorer as cs
                import mert_encoder as me
                reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
                cand_seeds = [x["seed"] for x in top3 if x["seed"] in reg]
                if stem == "other" and not is_v10_plus:
                    for extra in seed_vocab:
                        if extra in allowed and extra in reg and extra not in cand_seeds:
                            cand_seeds.append(extra)
                elif stem != "other":
                    for extra in cand_list:
                        if extra in reg and extra not in cand_seeds:
                            cand_seeds.append(extra)
                v_dir = os.path.join(out_sub, "_clap_verify")
                best_s, best_sc, best_clap = pred_seed, -1e9, 0.0
                ref_mert = me.pooled_embedding(cleaned_wav) if use_mert else None
                for cs_name in cand_seeds:
                    info = reg[cs_name]
                    # For v10+, render candidate using Student's seed-conditioned params so raw default EQ
                    # differences never unfairly penalize the true instrument!
                    if is_v10_plus:
                        with torch.no_grad():
                            f_idx = torch.full((len(xt),), seed_vocab.index(cs_name), dtype=torch.long, device=device)
                            _, p_c = model(xt, seed_idx=f_idx)
                            if len(xt) > 1:
                                w_p = torch.tensor([0.60, 0.20, 0.20], device=device)[:len(xt)].view(-1, 1)
                                w_p = w_p / w_p.sum()
                                pv_c = (w_p * p_c).sum(dim=0).cpu().numpy()
                            else:
                                pv_c = p_c.mean(dim=0).cpu().numpy()
                        cfg0 = sm.decode_params(pv_c, cs_name)
                    else:
                        cfg0 = copy.deepcopy(vcs.DEFAULT_CONFIG)
                        cfg0["engine"] = "seed_sfz"
                        cfg0["seed_instrument"] = cs_name
                        cfg0["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
                        cfg0["sfz"]["ampeg_attack"] = info["default_attack"]
                        cfg0["sfz"]["ampeg_release"] = info["default_release"]
                        cfg0["sfz"]["lfo_vibrato_cents"] = 0.0
                    b0 = vcs.compile_and_render(
                        song, kb_model, stem, cfg0, os.path.join(v_dir, cs_name), cached_clean_wav=cleaned_wav
                    )
                    m0 = pe.evaluate_pair(
                        cleaned_wav, b0["audition_wav"],
                        aligned_phrase=True, apply_eval_reverb=True, use_clap=False, seed_instrument=cs_name,
                    )
                    c_sim = cs.clap_audio_similarity(cleaned_wav, b0["audition_wav"], variant=clap_variant)
                    c_sim = float(c_sim) if c_sim is not None else 0.0
                    s_prob = float(masked_probs[seed_vocab.index(cs_name)])
                    if use_mert and ref_mert is not None:
                        cand_mert = me.pooled_embedding(b0["audition_wav"])
                        m_sim = float(np.dot(ref_mert, cand_mert)) if cand_mert is not None else 0.0
                        comb = 0.50 * s_prob + 0.30 * c_sim + 0.20 * m_sim
                    else:
                        comb = 0.60 * c_sim + 0.40 * s_prob
                    if not m0["clipping"] and comb > best_sc:
                        best_sc = comb
                        best_s = cs_name
                        best_clap = c_sim
                pred_seed = best_s
                tag_v = "student_rescue+verify" if rescue_triggered else "student+verify"
                routing_note = f"{tag_v} ({pred_seed}, clap={best_clap:.3f})"
                shutil.rmtree(v_dir, ignore_errors=True)
            except Exception:
                pass

        # Always re-evaluate param head conditioned on final chosen seed when residual_params is active
        if residual_params:
            with torch.no_grad():
                xt = torch.from_numpy(x_batch).to(device)
                forced_idx = torch.full((len(xt),), seed_vocab.index(pred_seed), dtype=torch.long, device=device)
                _, p_pred_forced = model(xt, seed_idx=forced_idx)
                if is_v10_plus and len(xt) > 1:
                    w_p = torch.tensor([0.60, 0.20, 0.20], device=device)[:len(xt)].view(-1, 1)
                    w_p = w_p / w_p.sum()
                    p_vec = (w_p * p_pred_forced).sum(dim=0).cpu().numpy()
                else:
                    p_vec = p_pred_forced.mean(dim=0).cpu().numpy()

        voice_cfg = sm.decode_params(p_vec, pred_seed)

        # deep_v11: Dual-Transcriber Best-Alignment (basic-pitch ONNX vs full-clip CQT) +
        # Multi-Archetype Seed Variant Selection before final 4-band shelf+peak polish!
        cached_ev = None
        transcriber_used = "cqt_default"
        chosen_variant = "default"
        variant_log = []
        if arch == "v11_mert_biquad":
            cached_ev, transcriber_used = vcs.select_best_transcription(
                song, kb_model, stem, pred_seed, cleaned_wav, voice_cfg, out_sub
            )

        # Render exact 1-shot baseline on locked events (honest pre-polish before_local_score!)
        build = vcs.compile_and_render(
            song, kb_model, stem, voice_cfg, out_sub,
            cached_clean_wav=cleaned_wav, cached_events=cached_ev,
        )
        eval_m = pe.evaluate_pair(
            cleaned_wav, build["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=pred_seed,
        )
        oneshot_before_ls = float(eval_m["local_score"])
        oneshot_before_clap = float(eval_m.get("clap_sim") or 0.0)

        # Upgraded multi-archetype variant selection + 4-band shelf/peak & closed-form articulation polish
        polish_info = None
        if polish:
            polish_in_cfg = build["config"]
            if arch == "v11_mert_biquad":
                chosen_variant, v_cfg, variant_log = tl.select_best_seed_variant(
                    song, kb_model, stem, build["config"], cleaned_wav, out_sub,
                    cached_events=build.get("events"), clap_variant=clap_variant, use_mert=use_mert,
                )
                polish_in_cfg = v_cfg
            p_b, p_m, polish_info = tl.trust_region_polish(
                song, kb_model, stem, polish_in_cfg, cleaned_wav, out_sub,
                cached_events=build.get("events"),
                max_evals=max(10, int(polish_evals)) if arch == "v11_mert_biquad" else polish_evals,
                prior_weight=0.8 if arch == "v11_mert_biquad" else 1.2,
            )
            # Keep true 1-shot baseline in polish_info so before->after reflects full v11 gain honestly
            if arch == "v11_mert_biquad":
                # Guard against variant+polish ever scoring below clean 1-shot baseline
                if float(p_m["local_score"]) < oneshot_before_ls - 0.5 and not eval_m.get("clipping"):
                    p_b, p_m = build, eval_m
                    chosen_variant = "default"
                polish_info["before_local_score"] = round(oneshot_before_ls, 2)
                polish_info["after_local_score"] = round(float(p_m["local_score"]), 2)
                polish_info["delta_local_score"] = round(float(p_m["local_score"]) - oneshot_before_ls, 2)
                polish_info["before_clap"] = round(oneshot_before_clap, 4)
                polish_info["after_clap"] = round(float(p_m.get("clap_sim") or 0.0), 4)
                polish_info["seed_variant"] = chosen_variant
                polish_info["transcriber"] = transcriber_used

            if p_b["sfz_path"] != build["sfz_path"] and os.path.isfile(p_b["sfz_path"]):
                shutil.copy2(p_b["sfz_path"], build["sfz_path"])
                shutil.copy2(p_b["audition_wav"], build["audition_wav"])
                build["config"] = p_b["config"]
                build["render_info"] = p_b["render_info"]
                eval_m = p_m
            shutil.rmtree(os.path.join(out_sub, "_tr_polish"), ignore_errors=True)

        results.append({
            "stem": stem,
            "keyboard": kb,
            "routing_reason": routing_note,
            "raw_rms_dbfs": rms_db,
            "loud_active_pct": loud_pct,
            "infer_time_ms": infer_ms,
            "predicted_seed": pred_seed,
            "seed_variant": chosen_variant,
            "transcriber": transcriber_used,
            "variant_candidates": variant_log,
            "top3_seeds": top3,
            "voice_config": build["config"],
            "sfz_path": build["sfz_path"],
            "audition_wav": build["audition_wav"],
            "render_info": build["render_info"],
            "perceptual_eval": eval_m,
            "polish_info": polish_info,
        })

    # Vocal-Pop Right-Hand Prior: if right hand has no usable melodic stem & vocals are active -> Piano
    if "right" not in assigned_keyboards and vocals_active:
        out_sub = os.path.join(sub_base, "right_piano")
        os.makedirs(out_sub, exist_ok=True)
        piano_cfg = copy.deepcopy(vcs.DEFAULT_CONFIG)
        piano_cfg["engine"] = "seed_sfz"
        piano_cfg["seed_instrument"] = "piano"
        piano_cfg["sfz"]["cutoff_hz"] = 12000.0
        piano_cfg["sfz"]["ampeg_attack"] = 0.002
        piano_cfg["sfz"]["ampeg_release"] = 0.45
        piano_cfg["sfz"]["eq1_db"] = 0.0
        piano_cfg["sfz"]["eq2_db"] = 0.0
        piano_cfg["sfz"]["eq3_db"] = 1.0

        build = vcs.compile_and_render(
            song, "right", "vocals", piano_cfg, out_sub, cached_clean_wav=vocals_path
        )
        results.insert(0, {
            "stem": "vocals (prior->piano)",
            "keyboard": "right",
            "routing_reason": "vocal_pop_prior (vocals active, no melodic instrument stem)",
            "raw_rms_dbfs": v_rms,
            "loud_active_pct": v_loud,
            "infer_time_ms": 0.0,
            "predicted_seed": "piano",
            "top3_seeds": [{"seed": "piano", "prob": 1.0}],
            "voice_config": build["config"],
            "sfz_path": build["sfz_path"],
            "audition_wav": build["audition_wav"],
            "render_info": build["render_info"],
            "perceptual_eval": None,
            "polish_info": None,
        })

    train_metrics = {}
    cand_metrics = ckpt_path.replace(".pt", "_metrics.json")
    if os.path.isfile(cand_metrics):
        train_metrics = json.load(open(cand_metrics, encoding="utf-8"))
    elif os.path.isfile(DEFAULT_METRICS):
        train_metrics = json.load(open(DEFAULT_METRICS, encoding="utf-8"))

    report_json_path = os.path.join(report_dir, f"{report_prefix}_report.json")
    report_md_path = os.path.join(report_dir, f"{report_prefix}_report.md")

    payload = {
        "song": song,
        "checkpoint": os.path.abspath(ckpt_path),
        "training_metrics": train_metrics,
        "stem_inventory": stem_inventory,
        "results": results,
        "report_json": os.path.abspath(report_json_path),
        "report_md": os.path.abspath(report_md_path),
    }
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        f"# Student Model Report ({report_prefix}) — {song}",
        "",
        f"- **Checkpoint:** `{os.path.abspath(ckpt_path)}`",
        f"- **Held-out Real Val Seed Acc:** {train_metrics.get('post_real_val_seed_acc_pct', train_metrics.get('val_seed_acc_pct', '-'))}% | "
        f"**Real Val Param MAE:** {train_metrics.get('post_real_val_param_mae_norm', train_metrics.get('val_param_mae_norm', '-'))}",
        f"- **Report JSON:** `{os.path.abspath(report_json_path)}`",
        "",
        "## 1. Stem Inventory & Cross-Stem Bleed Gate",
        "",
        "| Stem | Raw RMS (dBFS) | Active > -30 dBFS | Status | Assigned Keyboard |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in stem_inventory:
        lines.append(
            f"| {s['stem']} | {s['rms_dbfs']} | {s.get('loud_active_pct', '-')}% | "
            f"{s['status']} | {s.get('keyboard', '-')} |"
        )

    lines += [
        "",
        "## 2. 1-Shot Keyboard Routing & Audio Quality (Zero API Calls)",
        "",
        "| KB | Source Stem | Routing / Seed (Top-3) | Cutoff (Hz) | EQ (dB) | Local Score (Polish) | CLAP | Peak / RMS | Audition WAV |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        t3 = ", ".join(f"{x['seed']} ({x['prob']*100:.0f}%)" for x in r["top3_seeds"])
        sfz_c = r["voice_config"]["sfz"]
        eq_s = f"{sfz_c['eq1_db']:+.1f}/{sfz_c['eq2_db']:+.1f}/{sfz_c['eq3_db']:+.1f}"
        em = r["perceptual_eval"]
        pi = r.get("polish_info")
        if em:
            p_tag = f" ({pi['before_local_score']}->{pi['after_local_score']})" if pi else ""
            score_s = f"{em['local_score']}{p_tag} / LTAS {em['ltas_mae_db']}dB"
            clap_s = f"{em['clap_sim']:.3f}" if em.get("clap_sim") is not None else "-"
        else:
            score_s = "prior (vocal melody -> piano)"
            clap_s = "-"
        ri = r["render_info"]
        lines.append(
            f"| {r['keyboard']} | {r['stem']} | {t3} | {sfz_c['cutoff_hz']:.0f} | {eq_s} | "
            f"{score_s} | {clap_s} | {ri['peak_dbfs']} / {ri['rms_dbfs']} dBFS | `{r['audition_wav']}` |"
        )

    lines += ["", "## 3. Generated Files", ""]
    for r in results:
        lines.append(f"- **{r['keyboard']} ({r['stem']})**: SFZ `{r['sfz_path']}` | WAV `{r['audition_wav']}`")

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote:\n  {report_json_path}\n  {report_md_path}")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Student Model inference and generate report.")
    ap.add_argument("--song", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--report-prefix", default="v9")
    ap.add_argument("--no-clap-verify", action="store_true")
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--polish-evals", type=int, default=8)
    ap.add_argument("--no-bleed-gate", action="store_true")
    args = ap.parse_args()
    run_inference(
        args.song, args.checkpoint, report_prefix=args.report_prefix,
        clap_verify_other=(not args.no_clap_verify),
        polish=(not args.no_polish),
        polish_evals=args.polish_evals,
        cross_bleed_gate=(not args.no_bleed_gate),
    )
