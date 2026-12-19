"""Run 1-shot inference with pretrained Student Model on a song and write .json + .md report (Phase 1.2)."""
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

DEFAULT_CKPT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase12.pt")
DEFAULT_METRICS = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase12_metrics.json")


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


def _find_stem(stem_dir, name):
    for ext in (".flac", ".wav"):
        cand = os.path.join(stem_dir, f"{name}{ext}")
        if os.path.isfile(cand):
            return cand
    return None


def run_inference(song, ckpt_path=DEFAULT_CKPT, report_prefix="phase12",
                  clap_verify_other=True, polish=True):
    import teacher_loop as tl
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_mean = ckpt["feat_mean"]
    feat_std = ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]

    use_clap = bool(ckpt.get("use_clap", False))
    in_dim = int(ckpt.get("in_dim", sm.FUSED_IN_DIM if use_clap else sm.LEGACY_IN_DIM))
    dropout = float(ckpt.get("dropout", 0.25 if use_clap else 0.15))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.VoiceConfigStudent(
        in_dim=in_dim, n_seeds=len(seed_vocab), n_params=len(ckpt["param_names"]),
        hidden=int(ckpt.get("hidden", 384)), use_clap=use_clap, dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
    if not os.path.isdir(stem_dir):
        raise FileNotFoundError(f"Stem directory not found: {stem_dir}")

    slug = tone_paths.song_slug(song)
    report_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", slug)
    sub_base = report_dir if report_prefix == "phase12" else os.path.join(report_dir, report_prefix)
    if os.path.isdir(sub_base):
        for item in os.listdir(sub_base):
            p = os.path.join(sub_base, item)
            if os.path.isdir(p) and item not in ("phase13",):
                shutil.rmtree(p, ignore_errors=True)
    os.makedirs(sub_base, exist_ok=True)

    stem_inventory = []
    results = []
    assigned_keyboards = set()
    kb_role_map = {"bass": "pedal", "guitar": "left", "piano": "right", "other": "right"}

    # Check vocals for vocal-pop Right-Hand Piano prior
    vocals_path = _find_stem(stem_dir, "vocals")
    vocals_active = False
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

    for stem in ("guitar", "piano", "bass", "other"):
        src_path = _find_stem(stem_dir, stem)
        if not src_path:
            continue

        rms_db, loud_pct = _stem_activity(src_path)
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

        kb = kb_role_map.get(stem, "right")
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
        feat = af.extract_features(cleaned_wav, sr=22050)
        x_norm = (feat - feat_mean) / feat_std
        if use_clap:
            import clap_scorer
            c_emb = clap_scorer.audio_embedding(cleaned_wav)
            if c_emb is None:
                c_emb = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            x_in = np.concatenate([x_norm, c_emb, sm.KB_TO_OH[kb]]).astype(np.float32)
        else:
            x_in = np.concatenate([x_norm, sm.KB_TO_OH[kb]]).astype(np.float32)
        with torch.no_grad():
            xt = torch.from_numpy(x_in).unsqueeze(0).to(device)
            s_log, p_pred = model(xt)
            probs = torch.softmax(s_log, dim=1).squeeze(0).cpu().numpy()
            p_vec = p_pred.squeeze(0).cpu().numpy()
        infer_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)

        allowed = set(sm.allowed_seeds_for_stem(stem))
        masked_probs = np.array([
            float(probs[i]) if seed_vocab[i] in allowed else 0.0
            for i in range(len(seed_vocab))
        ], dtype=np.float64)
        if masked_probs.sum() > 0:
            masked_probs /= masked_probs.sum()
        else:
            for i in range(len(seed_vocab)):
                if seed_vocab[i] in allowed:
                    masked_probs[i] = 1.0 / max(1, len(allowed))

        top3_idx = np.argsort(masked_probs)[::-1][:3]
        top3 = [{"seed": seed_vocab[int(i)], "prob": round(float(masked_probs[int(i)]), 4)} for i in top3_idx]
        pred_seed = top3[0]["seed"]
        routing_note = f"student_model ({pred_seed}, {top3[0]['prob']*100:.1f}%)"

        # Offline CLAP audio-to-audio seed verification on `other` stems (zero API cost)
        if clap_verify_other and stem == "other" and len(allowed) > 1:
            try:
                reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
                # Evaluate top-3 Student candidates + any high-prior melodic seeds
                cand_seeds = [x["seed"] for x in top3 if x["seed"] in reg]
                # Also ensure top CLAP zero-shot or melodic seeds aren't missed if Student is uncertain
                for extra in ("violin", "flute", "saxophone", "strings_ensemble", "piano", "electric_piano", "acoustic_guitar"):
                    if extra in allowed and extra in reg and extra not in cand_seeds:
                        cand_seeds.append(extra)
                v_dir = os.path.join(out_sub, "_clap_verify")
                best_s, best_sc, best_clap = pred_seed, -1e9, 0.0
                for cs_name in cand_seeds:
                    info = reg[cs_name]
                    cfg0 = copy.deepcopy(vcs.DEFAULT_CONFIG)
                    cfg0["engine"] = "seed_sfz"
                    cfg0["seed_instrument"] = cs_name
                    cfg0["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
                    cfg0["sfz"]["ampeg_attack"] = info["default_attack"]
                    cfg0["sfz"]["ampeg_release"] = info["default_release"]
                    cfg0["sfz"]["lfo_vibrato_cents"] = 0.0
                    b0 = vcs.compile_and_render(
                        song, kb, stem, cfg0, os.path.join(v_dir, cs_name), cached_clean_wav=cleaned_wav
                    )
                    m0 = pe.evaluate_pair(
                        cleaned_wav, b0["audition_wav"],
                        aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=cs_name,
                    )
                    c_sim = float(m0["clap_sim"]) if m0.get("clap_sim") is not None else 0.0
                    s_prob = float(masked_probs[seed_vocab.index(cs_name)])
                    comb = 0.70 * c_sim + 0.30 * s_prob
                    if not m0["clipping"] and comb > best_sc:
                        best_sc = comb
                        best_s = cs_name
                        best_clap = c_sim
                pred_seed = best_s
                routing_note = f"student+clap_verify ({pred_seed}, clap={best_clap:.3f})"
                shutil.rmtree(v_dir, ignore_errors=True)
            except Exception:
                pass

        voice_cfg = sm.decode_params(p_vec, pred_seed)
        build = vcs.compile_and_render(
            song, kb, stem, voice_cfg, out_sub, cached_clean_wav=cleaned_wav
        )
        eval_m = pe.evaluate_pair(
            cleaned_wav, build["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=pred_seed,
        )

        # Optional fast 2-pass analytical auto-EQ polish (zero API cost)
        if polish:
            best_b, best_m = build, eval_m
            cur_cfg, cur_m = build["config"], eval_m
            p_dir = os.path.join(out_sub, "_polish")
            for p_i in range(2):
                cand_cfg = tl._analytical_auto_eq(cur_cfg, cur_m)
                b_p = vcs.compile_and_render(
                    song, kb, stem, cand_cfg, os.path.join(p_dir, f"p{p_i}"),
                    cached_clean_wav=cleaned_wav, cached_events=build.get("events"),
                )
                m_p = pe.evaluate_pair(
                    cleaned_wav, b_p["audition_wav"],
                    aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=pred_seed,
                )
                cur_cfg, cur_m = b_p["config"], m_p
                if not m_p["clipping"] and float(m_p["local_score"]) > float(best_m["local_score"]):
                    best_b, best_m = b_p, m_p
            if best_b is not build:
                # Copy polished SFZ & audition WAV to main out_sub
                shutil.copy2(best_b["sfz_path"], build["sfz_path"])
                shutil.copy2(best_b["audition_wav"], build["audition_wav"])
                build["config"] = best_b["config"]
                build["render_info"] = best_b["render_info"]
                eval_m = best_m
            shutil.rmtree(p_dir, ignore_errors=True)

        results.append({
            "stem": stem,
            "keyboard": kb,
            "routing_reason": routing_note,
            "raw_rms_dbfs": rms_db,
            "loud_active_pct": loud_pct,
            "infer_time_ms": infer_ms,
            "predicted_seed": pred_seed,
            "top3_seeds": top3,
            "voice_config": build["config"],
            "sfz_path": build["sfz_path"],
            "audition_wav": build["audition_wav"],
            "render_info": build["render_info"],
            "perceptual_eval": eval_m,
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
        f"# Phase 1.2 Student Model Report — {song}",
        "",
        f"- **Checkpoint:** `{os.path.abspath(ckpt_path)}`",
        f"- **Val Seed Accuracy:** {train_metrics.get('val_seed_acc_pct', '-')}% | **Val Loss:** {train_metrics.get('val_loss', '-')}",
        f"- **Report JSON:** `{os.path.abspath(report_json_path)}`",
        "",
        "## 1. Stem Inventory & Usability Gate",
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
        "| KB | Source Stem | Routing / Seed (Top-3) | Cutoff (Hz) | EQ (110/750/4k dB) | Local Score | Peak / RMS | Audition WAV |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        t3 = ", ".join(f"{x['seed']} ({x['prob']*100:.0f}%)" for x in r["top3_seeds"])
        sfz_c = r["voice_config"]["sfz"]
        eq_s = f"{sfz_c['eq1_db']:+.1f}/{sfz_c['eq2_db']:+.1f}/{sfz_c['eq3_db']:+.1f}"
        em = r["perceptual_eval"]
        score_s = f"{em['local_score']} (LTAS {em['ltas_mae_db']} dB)" if em else "prior (vocal melody -> piano)"
        ri = r["render_info"]
        lines.append(
            f"| {r['keyboard']} | {r['stem']} | {t3} | {sfz_c['cutoff_hz']:.0f} | {eq_s} | "
            f"{score_s} | {ri['peak_dbfs']} / {ri['rms_dbfs']} dBFS | `{r['audition_wav']}` |"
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
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--report-prefix", default="phase12")
    ap.add_argument("--no-clap-verify", action="store_true")
    ap.add_argument("--no-polish", action="store_true")
    args = ap.parse_args()
    run_inference(
        args.song, args.checkpoint, report_prefix=args.report_prefix,
        clap_verify_other=(not args.no_clap_verify),
        polish=(not args.no_polish),
    )
