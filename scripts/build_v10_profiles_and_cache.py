"""Build deep_v10 dual-backbone (MERT-v1-95M + CLAP-Music) register-aware profiles & physics cache.

Artifacts written under `workspace/ai_trainer/datasets/`:
  1. `seed_neutral_profiles_v10.npz`:
     - `seed_neutral_ac_reg`: (11, 3, 84) float32 low/mid/high register acoustic baselines per seed
     - `seed_reg_centers_raw`: (11, 3) float32 raw `midi_med` register centers per seed
     - `seed_neutral_ac`: (11, 84) float32 overall neutral acoustic baseline per seed
     - `seed_neutral_clap`: (11, 512) float32 L2-norm CLAP-Music neutral SFZ audio prototypes
     - `clap_text_protos`: (11, 512) float32 L2-norm CLAP-Music multi-prompt text prototypes
     - `seed_neutral_mert`: (11, 13, 768) float32 L2-norm MERT-v1-95M per-layer neutral prototypes
     - `seed_vocab`: (11,) str
  2. `real_traj_cache_v10.npz`:
     - Multi-window (3x) `ac(84)` + `clap_music(512)` + `mert(13x768)` across ALL existing
       `trajectories_v5..v9` (tagged `is_v9_gold=True`) PLUS all newly verified `v10` stems.
     - Precomputed exact differentiable-biquad physics targets (`raw_spec_db(64)`,
       `ref_spec_db(64)`, `oct_weights(8)`, `mean_vel`, `y_param_canon(12)`) via 1-pass
       neutral SFZ rendering per stem — unlocking closed-loop physics-informed spectral loss
       on 100% of real stems at zero API cost!
"""
import argparse
import concurrent.futures
import copy
import glob
import json
import os
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import audio_features as af  # noqa: E402
import clap_scorer as cs  # noqa: E402
import diff_biquad as dbq  # noqa: E402
import generate_synthetic_data as gsd  # noqa: E402
import infer_student as ist  # noqa: E402
import mert_encoder as me  # noqa: E402
import native_render as nr  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import stem_cleaner  # noqa: E402
import student_model as sm  # noqa: E402
import tone_paths  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
PROFILES_PATH = os.path.join(DATASET_DIR, "seed_neutral_profiles_v10.npz")
REAL_CACHE_PATH = os.path.join(DATASET_DIR, "real_traj_cache_v10.npz")
REAL_CACHE_META = os.path.join(DATASET_DIR, "real_traj_cache_v10_meta.json")
DEFAULT_MANIFEST = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "verified_stem_seeds.json")
CLEAN_V10_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "runs_v10", "cleaned")

# 3 pitch register spans (low, mid, high) per seed for register-conditioned neutral acoustic profiles
SEED_REGISTER_BINS = {
    "piano":            [(38, 52), (55, 70), (72, 88)],
    "electric_piano":   [(40, 54), (55, 70), (72, 86)],
    "acoustic_guitar":  [(42, 54), (54, 66), (66, 78)],
    "electric_guitar":  [(42, 54), (54, 66), (66, 80)],
    "bass":             [(28, 38), (38, 48), (48, 58)],
    "violin":           [(55, 66), (67, 78), (79, 90)],
    "strings_ensemble": [(40, 54), (55, 70), (71, 86)],
    "flute":            [(60, 70), (71, 81), (82, 92)],
    "saxophone":        [(48, 58), (59, 70), (71, 82)],
    "trumpet":          [(54, 63), (64, 73), (74, 83)],
    "organ":            [(38, 52), (54, 69), (70, 84)],
}


def build_seed_neutral_profiles_v10(out_path=PROFILES_PATH, n_per_reg=3, max_workers=4):
    """Render 9 register-stratified neutral phrases per seed (3 low / 3 mid / 3 high)."""
    import librosa
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_dir = os.path.join(_cache_env.CACHE_ROOT, "v10_neutral_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    registry = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    clap_var = "music" if cs.has_clap_music() else "unfused"
    cs._get_clap(variant=clap_var)
    cs._get_clap(variant="unfused")
    me._get_mert()
    text_protos = cs.get_seed_text_prototypes(sm.SEED_VOCAB, variant=clap_var)
    text_protos_u = cs.get_seed_text_prototypes(sm.SEED_VOCAB, variant="unfused")
    if text_protos is None:
        raise RuntimeError("CLAP unavailable; cannot build v10 profiles.")

    rng_master = np.random.default_rng(2027)
    jobs = []
    for seed_idx, seed_name in enumerate(sm.SEED_VOCAB):
        reg_bins = SEED_REGISTER_BINS[seed_name]
        for reg_idx, (lo_m, hi_m) in enumerate(reg_bins):
            for k in range(n_per_reg):
                jobs.append((seed_idx, seed_name, reg_idx, lo_m, hi_m, k, int(rng_master.integers(0, 2**31 - 1))))

    def render_worker(job):
        seed_idx, seed_name, reg_idx, lo_m, hi_m, k, sub_seed = job
        rng = np.random.default_rng(sub_seed)
        info = registry[seed_name]
        _, _, kb_role, note_dur = gsd.SEED_REGISTER[seed_name]
        sfz_cfg = copy.deepcopy(vcs.DEFAULT_CONFIG["sfz"])
        sfz_cfg["cutoff_hz"] = float(info.get("default_cutoff_hz", sfz_cfg["cutoff_hz"]))
        sfz_cfg["ampeg_attack"] = float(info.get("default_attack", sfz_cfg["ampeg_attack"]))
        sfz_cfg["ampeg_release"] = float(info.get("default_release", sfz_cfg["ampeg_release"]))
        sfz_cfg["lfo_vibrato_cents"] = 0.0
        poly = (seed_name in gsd._CHORDAL_SEEDS) and (k % 2 == 1)
        events = gsd._random_phrase(rng, lo_m, hi_m, note_dur, polyphonic=poly)

        tag = f"{seed_name}_r{reg_idx}_{k:02d}"
        sfz_path = os.path.join(tmp_dir, f"{tag}.sfz")
        wav_path = os.path.join(tmp_dir, f"{tag}.wav")
        try:
            vcs._write_seed_sfz_from_cfg(
                sfz_path, info["sfz_path"], sfz_cfg, kb_role,
                volume_db=float(info.get("volume_db", 0.0)),
            )
            nr.render_sfz(sfz_path, events, wav_path, sr=22050)
            y, _ = librosa.load(wav_path, sr=22050, mono=True)
            y = y.astype(np.float32)
            # Mild neutral room reverb on half of phrases
            if (reg_idx + k) % 2 == 1:
                try:
                    from pedalboard import Reverb
                    rev = Reverb(room_size=0.35, damping=0.58, wet_level=0.12, dry_level=1.0)
                    y = rev(y, 22050)
                except Exception:
                    pass
            ac = af.extract_features(y.astype(np.float64), sr=22050)
            return seed_idx, reg_idx, ac, y
        finally:
            for p in (sfz_path, wav_path):
                if os.path.isfile(p):
                    try:
                        os.unlink(p)
                    except Exception:
                        pass

    n_seeds = len(sm.SEED_VOCAB)
    ac_reg_buckets = [[[] for _ in range(3)] for _ in range(n_seeds)]
    clap_buckets = [[] for _ in range(n_seeds)]
    clap_u_buckets = [[] for _ in range(n_seeds)]
    mert_buckets = [[] for _ in range(n_seeds)]

    print(f"[v10 profiles] Rendering {len(jobs)} register-stratified neutral phrases (clap={clap_var}+unfused, mert={me.has_mert()})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for idx_done, (s_idx, r_idx, ac, y) in enumerate(ex.map(render_worker, jobs), 1):
            ac_reg_buckets[s_idx][r_idx].append(ac)
            ce = cs.audio_embedding(y, sr=22050, variant=clap_var)
            if ce is None:
                ce = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            clap_buckets[s_idx].append(ce)
            ceu = cs.audio_embedding(y, sr=22050, variant="unfused")
            if ceu is None:
                ceu = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            clap_u_buckets[s_idx].append(ceu)
            ml = me.layer_embeddings(y, sr=22050)
            if ml is None:
                ml = np.zeros((sm.MERT_LAYERS, sm.MERT_DIM), dtype=np.float32)
            mert_buckets[s_idx].append(ml)
            if idx_done % 33 == 0 or idx_done == len(jobs):
                print(f"  neutral phrases: {idx_done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    seed_neutral_ac_reg = np.zeros((n_seeds, 3, sm.ACOUSTIC_DIM), dtype=np.float32)
    seed_reg_centers_raw = np.zeros((n_seeds, 3), dtype=np.float32)
    for s in range(n_seeds):
        for r in range(3):
            arr = np.stack(ac_reg_buckets[s][r], axis=0)
            seed_neutral_ac_reg[s, r] = arr.mean(axis=0)
            seed_reg_centers_raw[s, r] = float(seed_neutral_ac_reg[s, r, sm.MIDI_MED_AC_IDX])
    seed_neutral_ac = seed_neutral_ac_reg.mean(axis=1).astype(np.float32)

    seed_neutral_clap = []
    seed_neutral_clap_u = []
    seed_neutral_mert = []
    for s in range(n_seeds):
        mc = np.mean(np.stack(clap_buckets[s], axis=0), axis=0)
        mc = mc / (float(np.linalg.norm(mc)) + 1e-8)
        seed_neutral_clap.append(mc.astype(np.float32))

        mcu = np.mean(np.stack(clap_u_buckets[s], axis=0), axis=0)
        mcu = mcu / (float(np.linalg.norm(mcu)) + 1e-8)
        seed_neutral_clap_u.append(mcu.astype(np.float32))

        mm = np.mean(np.stack(mert_buckets[s], axis=0), axis=0)  # (13, 768)
        mm = mm / (np.linalg.norm(mm, axis=-1, keepdims=True) + 1e-8)
        seed_neutral_mert.append(mm.astype(np.float32))

    seed_neutral_clap = np.stack(seed_neutral_clap, axis=0).astype(np.float32)
    seed_neutral_clap_u = np.stack(seed_neutral_clap_u, axis=0).astype(np.float32)
    seed_neutral_mert = np.stack(seed_neutral_mert, axis=0).astype(np.float32)

    np.savez_compressed(
        out_path,
        seed_neutral_ac_reg=seed_neutral_ac_reg,
        seed_reg_centers_raw=seed_reg_centers_raw,
        seed_neutral_ac=seed_neutral_ac,
        seed_neutral_clap=seed_neutral_clap,
        clap_text_protos=text_protos.astype(np.float32),
        seed_neutral_clap_unfused=seed_neutral_clap_u,
        clap_unfused_text_protos=text_protos_u.astype(np.float32),
        seed_neutral_mert=seed_neutral_mert,
        clap_variant=np.array(clap_var),
        seed_vocab=np.array(sm.SEED_VOCAB),
    )
    print(f"[v10 profiles] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


def _extract_multi_windows_v10(wav_path, clap_var="music", sr=22050, n_win=3):
    """Extract up to `n_win` loudest non-overlapping 4.5s `(ac_84, clap_512, mert_13x768)` tuples."""
    import librosa
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    win = int(4.5 * sr)
    if len(y) <= win:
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

    out = []
    for seg in segs:
        ac = af.extract_features(seg, sr=sr)
        ce = cs.audio_embedding(seg.astype(np.float32), sr=sr, variant=clap_var)
        if ce is None:
            ce = np.zeros(sm.CLAP_DIM, dtype=np.float32)
        ceu = cs.audio_embedding(seg.astype(np.float32), sr=sr, variant="unfused")
        if ceu is None:
            ceu = np.zeros(sm.CLAP_DIM, dtype=np.float32)
        ml = me.layer_embeddings(seg.astype(np.float32), sr=sr)
        if ml is None:
            ml = np.zeros((sm.MERT_LAYERS, sm.MERT_DIM), dtype=np.float32)
        out.append((ac.astype(np.float32), ce.astype(np.float32), ceu.astype(np.float32), ml.astype(np.float16)))
    return out


def _compute_physics_target(song, keyboard, stem, seed_name, cleaned_wav, orig_sfz_cfg, registry, tmp_root):
    """Render 1 neutral SFZ phrase for `(song, stem, seed)` and solve exact differentiable biquad target."""
    info = registry[seed_name]
    init_cfg = copy.deepcopy(vcs.DEFAULT_CONFIG)
    init_cfg["engine"] = "seed_sfz"
    init_cfg["seed_instrument"] = seed_name
    init_cfg["sfz"]["cutoff_hz"] = float(info.get("default_cutoff_hz", 6500.0))
    init_cfg["sfz"]["ampeg_attack"] = float(info.get("default_attack", 0.005))
    init_cfg["sfz"]["ampeg_release"] = float(info.get("default_release", 0.35))
    init_cfg["sfz"]["lfo_vibrato_cents"] = 0.0
    # Keep real teacher time-domain envelope params if available
    if orig_sfz_cfg is not None:
        for tk in ("ampeg_attack", "ampeg_release", "amp_veltrack"):
            if tk in orig_sfz_cfg:
                init_cfg["sfz"][tk] = float(orig_sfz_cfg[tk])
    init_cfg, _ = vcs.validate_and_clamp(init_cfg)

    slug = tone_paths.song_slug(song)
    tdir = os.path.join(tmp_root, f"{slug}_{stem}_{seed_name}")
    try:
        b0 = vcs.compile_and_render(
            song, keyboard, stem, init_cfg, tdir, cached_clean_wav=cleaned_wav
        )
        events = b0.get("events") or []
        mean_vel = float(np.mean([e[3] for e in events])) if events else 0.75
        if mean_vel > 1.0:
            mean_vel /= 127.0
        mean_vel = float(np.clip(mean_vel, 0.25, 1.0))

        sr_eval = 22050
        y_ref = pe._load_active_slice(cleaned_wav, sr=sr_eval, max_sec=5.0)
        if seed_name in ("flute", "violin"):
            y_ref = pe._eval_hpf(y_ref, sr_eval, cutoff_hz=120.0)
        y_ref = pe._normalize_rms(y_ref)
        y_c0 = pe._normalize_rms(pe._load_cand_aligned(b0["audition_wav"], len(y_ref), sr=sr_eval))
        y_c0 = pe._apply_neutral_eval_reverb(y_c0, y_ref, sr=sr_eval)

        solved_cfg, sinfo = dbq.solve_sfz_spectral_params(
            y_ref, y_c0, b0["config"], sr=sr_eval, mean_vel=mean_vel,
            steps=160, lr=0.08, prior_cfg=b0["config"], prior_weight=0.04, eq_effort_w=0.08,
        )
        canon_vec = sm.encode_params(solved_cfg["sfz"], seed_name)
        neutral_vec = sm.encode_params(b0["config"]["sfz"], seed_name)
        # Measure neutral LTAS MAE for preference pair margin
        _, ref_oct = dbq.extract_log64_spectrum(y_ref, sr_eval)
        _, c0_oct = dbq.extract_log64_spectrum(y_c0, sr_eval)
        w = sinfo["oct_weights"]
        w_sum = float(w.sum()) + 1e-8
        neut_ltas = float(np.sum(w * np.abs((c0_oct - np.sum(w * c0_oct) / w_sum) - (ref_oct - np.sum(w * ref_oct) / w_sum))) / w_sum)
        return {
            "ok": True,
            "raw_spec_db": sinfo["raw_spec_db"].astype(np.float32),
            "ref_spec_db": sinfo["ref_spec_db"].astype(np.float32),
            "oct_weights": sinfo["oct_weights"].astype(np.float32),
            "mean_vel": mean_vel,
            "canon_vec": canon_vec.astype(np.float32),
            "neutral_vec": neutral_vec.astype(np.float32),
            "neut_ltas": neut_ltas,
            "pred_ltas": float(sinfo["pred_ltas_mae_db"]),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def build_real_cache_v10(manifest_path=DEFAULT_MANIFEST, out_npz=REAL_CACHE_PATH,
                         out_meta=REAL_CACHE_META, n_win=3, max_workers=4):
    """Build unified deep_v10 cache covering exact v9 84-traj gold benchmark + all new verified v10 stems."""
    t0 = time.perf_counter()
    registry = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.isfile(manifest_path) else {}

    clap_var = "music" if cs.has_clap_music() else "unfused"
    cs._get_clap(variant=clap_var)
    me._get_mert()

    # 1. Gather exact v9 84 trajectories first (identical gating as build_v9_profiles_and_cache.py)
    traj_dirs = [
        os.path.join(_cache_env.WORKSPACE, "ai_trainer", d)
        for d in ("trajectories_v5", "trajectories_v6", "trajectories_v7", "trajectories_v8", "trajectories_v9")
        if os.path.isdir(os.path.join(_cache_env.WORKSPACE, "ai_trainer", d))
    ]
    primary_docs = {}
    all_docs = []
    for d_idx, tdir in enumerate(traj_dirs):
        for tp in sorted(glob.glob(os.path.join(tdir, "*", "*_trajectory.json"))):
            try:
                d = json.load(open(tp, encoding="utf-8"))
            except Exception:
                continue
            traj = d.get("trajectory", [])
            if not traj:
                continue
            w_idx = int(d.get("winner_idx", 0))
            we = traj[w_idx]
            cfg = we.get("config", {})
            if cfg.get("engine") != "seed_sfz":
                continue
            seed_name = cfg.get("seed_instrument", "none")
            if seed_name not in sm.SEED_TO_IDX:
                continue
            cleaned_wav = we.get("cleaned_wav")
            if not cleaned_wav or not os.path.isfile(cleaned_wav):
                continue
            m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
            if m_entry.get("status") == "bleed_exclude":
                continue
            is_verified = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)
            proto = d.get("protocol", "")
            is_gemini = proto in ("deep_v7_gemini_audio", "deep_v8_gemini_audio", "deep_v9_gemini_audio")
            is_v9_local = proto == "deep_v9_local_dsp"
            best_ms = float(d.get("best_match_score", 0.0))
            best_ls = float(d.get("best_local_score", 0.0))
            best_clap = float(we.get("local_metrics", {}).get("clap_sim") or 0.0)
            if is_gemini:
                passes_q = (best_ms >= 5.5) or (is_verified and best_ms >= 4.0)
            elif is_v9_local:
                passes_q = is_verified and (best_ls >= 45.0 or best_clap >= 0.55)
            else:
                passes_q = (best_ms >= 5.5 and best_ls >= 55.0) or (is_verified and best_clap >= 0.65)
            if not passes_q:
                continue
            all_docs.append(d)
            key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
            proto_tier = 2 if is_gemini else (1 if is_v9_local else 0)
            rank = (proto_tier, 1 if d.get("converged") else 0, best_ms, best_ls, d_idx)
            if key not in primary_docs or rank > primary_docs[key][0]:
                primary_docs[key] = (rank, d)

    # Build unified entry list: first the 84 v9 gold trajectories, then new verified manifest stems
    entries = []
    covered_song_stem = set()
    key_to_idx = {}
    for key in sorted(primary_docs.keys()):
        d = primary_docs[key][1]
        traj = d["trajectory"]
        we = traj[int(d.get("winner_idx", 0))]
        cfg = we["config"]
        seed_name = cfg["seed_instrument"]
        proto = d.get("protocol", "")
        is_gem = proto in ("deep_v7_gemini_audio", "deep_v8_gemini_audio", "deep_v9_gemini_audio")
        is_v9_local = proto == "deep_v9_local_dsp"
        best_ms = float(d.get("best_match_score", 0.0))
        best_ls = float(d.get("best_local_score", 0.0))
        if is_v9_local:
            q_weight = float(np.clip(0.8 + 0.012 * max(0.0, best_ls - 45.0), 0.8, 1.5))
        else:
            q_weight = 1.8 if d.get("converged") else float(np.clip(0.5 + 0.35 * (best_ms - 5.5), 0.5, 1.5))
            if is_gem:
                q_weight = min(2.2, q_weight * 1.2)
        m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
        is_verified = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)
        idx = len(entries)
        key_to_idx[key] = idx
        covered_song_stem.add((d.get("song", ""), d.get("stem", "")))
        entries.append({
            "song": d.get("song", ""),
            "keyboard": d.get("keyboard", "right"),
            "stem": d.get("stem", "other"),
            "seed": seed_name,
            "cleaned_wav": we["cleaned_wav"],
            "orig_sfz": cfg["sfz"],
            "q_weight": q_weight,
            "is_verified": is_verified,
            "is_gemini": is_gem,
            "is_v9_gold": True,
            "protocol": proto,
            "best_ms": best_ms,
            "best_ls": best_ls,
        })

    # 2. Add ALL newly verified manifest stems (clean them once if not already cleaned)
    os.makedirs(CLEAN_V10_DIR, exist_ok=True)
    new_added = 0
    for mkey in sorted(manifest.keys()):
        m_entry = manifest[mkey]
        if m_entry.get("status") != "verified":
            continue
        seed_name = m_entry.get("seed")
        if seed_name not in sm.SEED_TO_IDX:
            continue
        if "|" not in mkey:
            continue
        song, stem = mkey.split("|", 1)
        if (song, stem) in covered_song_stem:
            continue
        stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
        if not os.path.isdir(stem_dir) or ist._find_stem(stem_dir, stem) is None:
            continue
        kb = "pedal" if stem == "bass" else ("left" if stem == "guitar" else "right")
        slug = tone_paths.song_slug(song)
        cdir = os.path.join(CLEAN_V10_DIR, f"{slug}_{stem}")
        cleaned_wav = None
        if os.path.isdir(cdir):
            wavs = glob.glob(os.path.join(cdir, "*.wav"))
            if wavs:
                cleaned_wav = wavs[0]
        if not cleaned_wav:
            try:
                crep = stem_cleaner.clean_stem(stem_dir, stem, out_dir=cdir, song_name=song)
                cleaned_wav = crep["cleaned_wav"]
            except Exception as e:
                print(f"  [skip clean fail] {song}|{stem}: {e}", flush=True)
                continue
        covered_song_stem.add((song, stem))
        entries.append({
            "song": song,
            "keyboard": kb,
            "stem": stem,
            "seed": seed_name,
            "cleaned_wav": cleaned_wav,
            "orig_sfz": None,
            "q_weight": 1.15,
            "is_verified": True,
            "is_gemini": False,
            "is_v9_gold": False,
            "protocol": "deep_v10_physics",
            "best_ms": 7.0,
            "best_ls": 0.0,
        })
        new_added += 1

    N = len(entries)
    print(f"[v10 cache] Total entries: {N} (v9_gold={sum(1 for e in entries if e['is_v9_gold'])}, new_v10={new_added})", flush=True)

    # 3. Extract 3-window acoustic + CLAP-Music + MERT-v1-95M features
    print(f"[v10 cache] Extracting 3-window ac(84) + clap({clap_var}, 512) + mert(13x768)...", flush=True)
    wav_to_feats = {}
    unique_wavs = sorted({e["cleaned_wav"] for e in entries})
    for idx_w, wp in enumerate(unique_wavs, 1):
        wav_to_feats[wp] = _extract_multi_windows_v10(wp, clap_var=clap_var, n_win=n_win)
        if idx_w % 20 == 0 or idx_w == len(unique_wavs):
            print(f"  wavs extracted: {idx_w}/{len(unique_wavs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. Precompute exact differentiable-biquad physics targets for ALL N entries (parallel sfizz_render!)
    tmp_phys = os.path.join(_cache_env.CACHE_ROOT, "v10_phys_tmp")
    shutil.rmtree(tmp_phys, ignore_errors=True)
    os.makedirs(tmp_phys, exist_ok=True)
    print(f"[v10 cache] Computing 1-pass neutral SFZ physics targets + canonical diff_biquad params for {N} stems...", flush=True)

    def phys_worker(idx_entry):
        idx, e = idx_entry
        res = _compute_physics_target(
            e["song"], e["keyboard"], e["stem"], e["seed"],
            e["cleaned_wav"], e["orig_sfz"], registry, tmp_phys,
        )
        return idx, res

    phys_results = [None] * N
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for done_i, (idx, res) in enumerate(ex.map(phys_worker, enumerate(entries)), 1):
            phys_results[idx] = res
            if done_i % 25 == 0 or done_i == N:
                ok_n = sum(1 for r in phys_results if r is not None and r.get("ok"))
                print(f"  physics targets: {done_i}/{N} (ok={ok_n}, {time.perf_counter() - t0:.1f}s)", flush=True)
    shutil.rmtree(tmp_phys, ignore_errors=True)

    # 5. Assemble arrays + preference pairs (original Teacher pairs + physics neutral-vs-canon pairs)
    ac_arr = np.zeros((N, n_win, sm.ACOUSTIC_DIM), dtype=np.float32)
    clap_arr = np.zeros((N, n_win, sm.CLAP_DIM), dtype=np.float32)
    clap_u_arr = np.zeros((N, n_win, sm.CLAP_DIM), dtype=np.float32)
    mert_arr = np.zeros((N, n_win, sm.MERT_LAYERS, sm.MERT_DIM), dtype=np.float16)
    n_win_arr = np.zeros(N, dtype=np.int32)
    ys_arr = np.zeros(N, dtype=np.int64)
    yp_orig_arr = np.zeros((N, len(sm.PARAM_NAMES)), dtype=np.float32)
    yp_canon_arr = np.zeros((N, len(sm.PARAM_NAMES)), dtype=np.float32)
    raw_spec_arr = np.zeros((N, dbq.N_SPEC_BINS), dtype=np.float32)
    ref_spec_arr = np.zeros((N, dbq.N_SPEC_BINS), dtype=np.float32)
    oct_w_arr = np.zeros((N, len(dbq.OCTAVE_BANDS_NP)), dtype=np.float32)
    mean_vel_arr = np.full(N, 0.75, dtype=np.float32)
    has_phys_arr = np.zeros(N, dtype=np.bool_)
    kb_arr = np.zeros((N, sm.KB_DIM), dtype=np.float32)
    qw_arr = np.zeros(N, dtype=np.float32)
    smask_arr = np.zeros(N, dtype=np.float32)
    is_gem_arr = np.zeros(N, dtype=np.bool_)
    is_v9_gold_arr = np.zeros(N, dtype=np.bool_)
    songs_arr, stems_arr, kbs_arr, protos_arr = [], [], [], []

    pref_tid, pref_w, pref_l, pref_gap = [], [], [], []

    for i, e in enumerate(entries):
        feats = wav_to_feats[e["cleaned_wav"]]
        n_win_arr[i] = len(feats)
        for wj, (ac_w, ce_w, ceu_w, ml_w) in enumerate(feats):
            ac_arr[i, wj] = ac_w
            clap_arr[i, wj] = ce_w
            clap_u_arr[i, wj] = ceu_w
            mert_arr[i, wj] = ml_w
        ys_arr[i] = sm.SEED_TO_IDX[e["seed"]]
        kb_arr[i] = sm.KB_TO_OH.get(e["keyboard"], sm.KB_TO_OH["right"])
        qw_arr[i] = e["q_weight"]
        smask_arr[i] = 1.0 if e["is_verified"] else 0.0
        is_gem_arr[i] = e["is_gemini"]
        is_v9_gold_arr[i] = e["is_v9_gold"]
        songs_arr.append(e["song"])
        stems_arr.append(e["stem"])
        kbs_arr.append(e["keyboard"])
        protos_arr.append(e["protocol"])

        pr = phys_results[i]
        if pr and pr.get("ok"):
            has_phys_arr[i] = True
            raw_spec_arr[i] = pr["raw_spec_db"]
            ref_spec_arr[i] = pr["ref_spec_db"]
            oct_w_arr[i] = pr["oct_weights"]
            mean_vel_arr[i] = pr["mean_vel"]
            yp_canon_arr[i] = pr["canon_vec"]
            if e["orig_sfz"] is not None:
                yp_orig_arr[i] = sm.encode_params(e["orig_sfz"], e["seed"])
            else:
                yp_orig_arr[i] = pr["canon_vec"]
            # Physics preference pair: canonical diff_biquad winner vs neutral default
            ltas_gain = pr["neut_ltas"] - pr["pred_ltas"]
            if ltas_gain >= 1.5:
                pref_tid.append(i)
                pref_w.append(pr["canon_vec"])
                pref_l.append(pr["neutral_vec"])
                pref_gap.append(float(np.clip(ltas_gain / 6.0, 0.5, 1.4)))
        else:
            vec = sm.encode_params(e["orig_sfz"], e["seed"]) if e["orig_sfz"] is not None else sm.default_param_vec(e["seed"])
            yp_orig_arr[i] = vec
            yp_canon_arr[i] = vec

    # Harvest original same-seed Teacher preference pairs across trajectories_v5..v9
    for d in all_docs:
        key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
        if key not in key_to_idx:
            continue
        tid = key_to_idx[key]
        traj = d["trajectory"]
        w_idx = int(d.get("winner_idx", 0))
        we = traj[w_idx]
        w_seed = we["config"]["seed_instrument"]
        if sm.SEED_TO_IDX.get(w_seed) != int(ys_arr[tid]):
            continue
        w_vec = sm.encode_params(we["config"]["sfz"], w_seed)
        w_ls = float(we.get("local_metrics", {}).get("local_score", 0.0))
        w_ms = float(we.get("match_score", 0.0))
        for j, ej in enumerate(traj):
            if j == w_idx:
                continue
            cfg_j = ej.get("config", {})
            if cfg_j.get("engine") != "seed_sfz" or cfg_j.get("seed_instrument") != w_seed:
                continue
            l_vec = sm.encode_params(cfg_j["sfz"], w_seed)
            l_ls = float(ej.get("local_metrics", {}).get("local_score", 0.0))
            l_ms = float(ej.get("match_score", 0.0))
            if (w_ms - l_ms >= 0.4) or (w_ls - l_ls >= 2.5):
                gap_w = float(np.clip(0.5 + 0.25 * max(0.0, w_ms - l_ms) + 0.04 * max(0.0, w_ls - l_ls), 0.5, 2.0))
                pref_tid.append(tid)
                pref_w.append(w_vec)
                pref_l.append(l_vec)
                pref_gap.append(gap_w)

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(
        out_npz,
        ac=ac_arr,
        clap=clap_arr,
        clap_unfused=clap_u_arr,
        mert=mert_arr,
        n_win=n_win_arr,
        y_seed=ys_arr,
        y_param=yp_orig_arr,
        y_param_canon=yp_canon_arr,
        raw_spec_db=raw_spec_arr,
        ref_spec_db=ref_spec_arr,
        oct_weights=oct_w_arr,
        mean_vel=mean_vel_arr,
        has_phys=has_phys_arr,
        kb_oh=kb_arr,
        q_weight=qw_arr,
        s_mask=smask_arr,
        is_gemini=is_gem_arr,
        is_v9_gold=is_v9_gold_arr,
        songs=np.array(songs_arr, dtype=object),
        stems=np.array(stems_arr, dtype=object),
        keyboards=np.array(kbs_arr, dtype=object),
        protocols=np.array(protos_arr, dtype=object),
        clap_variant=np.array(clap_var),
        pref_tid=np.array(pref_tid, dtype=np.int64),
        pref_w=np.stack(pref_w).astype(np.float32) if pref_w else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        pref_l=np.stack(pref_l).astype(np.float32) if pref_l else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        pref_gap=np.array(pref_gap, dtype=np.float32),
    )

    counts = {sm.SEED_VOCAB[c]: int((ys_arr == c).sum()) for c in range(len(sm.SEED_VOCAB))}
    meta = {
        "n_total": int(N),
        "n_v9_gold": int(is_v9_gold_arr.sum()),
        "n_new_v10": int((~is_v9_gold_arr).sum()),
        "n_songs": int(len(set(songs_arr))),
        "n_verified": int((smask_arr > 0.5).sum()),
        "n_has_phys": int(has_phys_arr.sum()),
        "n_pref_pairs": int(len(pref_tid)),
        "clap_variant": clap_var,
        "has_mert": bool(me.has_mert()),
        "per_seed_counts": counts,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[v10 cache] Saved {out_npz} -> {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return out_npz, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles-only", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()
    if not args.cache_only:
        build_seed_neutral_profiles_v10()
    if not args.profiles_only:
        build_real_cache_v10()
