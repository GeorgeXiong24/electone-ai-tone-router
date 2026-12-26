"""Build deep_v9 seed neutral acoustic/CLAP profiles and cached real-trajectory dataset.

Artifacts written under `workspace/ai_trainer/datasets/`:
  1. `seed_neutral_profiles_v9.npz`:
     - `seed_neutral_ac`: (11, 84) float32 mean acoustic signature of each neutral seed SFZ
     - `seed_neutral_clap`: (11, 512) float32 L2-normalized mean CLAP audio prototype per seed
     - `clap_text_protos`: (11, 512) float32 L2-normalized multi-prompt CLAP text prototypes
     - `seed_vocab`: (11,) str
  2. `real_traj_cache_v9.npz`:
     - Pre-extracted 3-window raw 84-d acoustic + 512-d CLAP features and preference pairs
       across `trajectories_v5..v9` for fast, leak-free 5-fold song-level CV and training.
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
import generate_synthetic_data as gsd  # noqa: E402
import native_render as nr  # noqa: E402
import student_model as sm  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
PROFILES_PATH = os.path.join(DATASET_DIR, "seed_neutral_profiles_v9.npz")
REAL_CACHE_PATH = os.path.join(DATASET_DIR, "real_traj_cache_v9.npz")
REAL_CACHE_META = os.path.join(DATASET_DIR, "real_traj_cache_v9_meta.json")
DEFAULT_MANIFEST = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "verified_stem_seeds.json")


def build_seed_neutral_profiles(out_path=PROFILES_PATH, n_phrases=8, max_workers=4):
    """Render neutral default SFZ phrases per seed and average 84-d acoustic & 512-d CLAP profiles."""
    import librosa
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_dir = os.path.join(_cache_env.CACHE_ROOT, "v9_neutral_tmp")
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    registry = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    cs._get_clap()
    text_protos = cs.get_seed_text_prototypes(sm.SEED_VOCAB)
    if text_protos is None:
        raise RuntimeError("CLAP model unavailable; cannot build deep_v9 prototypes.")

    rng_master = np.random.default_rng(2026)
    jobs = []
    for seed_idx, seed_name in enumerate(sm.SEED_VOCAB):
        for k in range(n_phrases):
            jobs.append((seed_idx, seed_name, k, int(rng_master.integers(0, 2**31 - 1))))

    def worker(job):
        seed_idx, seed_name, k, sub_seed = job
        rng = np.random.default_rng(sub_seed)
        info = registry[seed_name]
        lo_m, hi_m, kb_role, note_dur = gsd.SEED_REGISTER[seed_name]
        sfz_cfg = copy.deepcopy(vcs.DEFAULT_CONFIG["sfz"])
        sfz_cfg["cutoff_hz"] = float(info.get("default_cutoff_hz", sfz_cfg["cutoff_hz"]))
        sfz_cfg["ampeg_attack"] = float(info.get("default_attack", sfz_cfg["ampeg_attack"]))
        sfz_cfg["ampeg_release"] = float(info.get("default_release", sfz_cfg["ampeg_release"]))
        sfz_cfg["lfo_vibrato_cents"] = 0.0
        poly = (seed_name in gsd._CHORDAL_SEEDS) and (k % 2 == 1)
        events = gsd._random_phrase(rng, lo_m, hi_m, note_dur, polyphonic=poly)

        tag = f"{seed_name}_{k:02d}"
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
            # Apply mild neutral room reverb to half of phrases so prototypes align with mastered stems
            if k >= n_phrases // 2:
                try:
                    from pedalboard import Reverb
                    rev = Reverb(room_size=0.35, damping=0.58, wet_level=0.12, dry_level=1.0)
                    y = rev(y, 22050)
                except Exception:
                    pass
            ac = af.extract_features(y.astype(np.float64), sr=22050)
            ce = cs.audio_embedding(y.astype(np.float32), sr=22050)
            if ce is None:
                ce = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            return seed_idx, ac, ce
        finally:
            for p in (sfz_path, wav_path):
                if os.path.isfile(p):
                    os.unlink(p)

    ac_buckets = [[] for _ in sm.SEED_VOCAB]
    ce_buckets = [[] for _ in sm.SEED_VOCAB]
    print(f"[v9 profiles] Rendering {len(jobs)} neutral phrases ({n_phrases}/seed)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for idx_done, (s_idx, ac, ce) in enumerate(ex.map(worker, jobs), 1):
            ac_buckets[s_idx].append(ac)
            ce_buckets[s_idx].append(ce)
            if idx_done % 22 == 0 or idx_done == len(jobs):
                print(f"  neutral phrases: {idx_done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    seed_neutral_ac = np.stack([np.mean(b, axis=0) for b in ac_buckets], axis=0).astype(np.float32)
    seed_neutral_clap = []
    for b in ce_buckets:
        m = np.mean(np.stack(b, axis=0), axis=0)
        m = m / (float(np.linalg.norm(m)) + 1e-8)
        seed_neutral_clap.append(m.astype(np.float32))
    seed_neutral_clap = np.stack(seed_neutral_clap, axis=0).astype(np.float32)

    np.savez_compressed(
        out_path,
        seed_neutral_ac=seed_neutral_ac,
        seed_neutral_clap=seed_neutral_clap,
        clap_text_protos=text_protos.astype(np.float32),
        seed_vocab=np.array(sm.SEED_VOCAB),
    )
    print(f"[v9 profiles] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


def _extract_multi_windows_raw(wav_path, sr=22050, n_win=3):
    """Extract up to `n_win` active non-overlapping 4.5s `(ac_84, clap_512)` tuples."""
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
        ce = cs.audio_embedding(seg.astype(np.float32), sr=sr)
        if ce is None:
            ce = np.zeros(sm.CLAP_DIM, dtype=np.float32)
        out.append((ac.astype(np.float32), ce.astype(np.float32)))
    return out


def build_real_trajectory_cache(traj_dirs=None, manifest_path=DEFAULT_MANIFEST,
                                out_npz=REAL_CACHE_PATH, out_meta=REAL_CACHE_META, n_win=3):
    """Scan all trajectory directories, apply quality/bleed gating, and cache multi-window features."""
    t0 = time.perf_counter()
    if traj_dirs is None:
        traj_dirs = [
            os.path.join(_cache_env.WORKSPACE, "ai_trainer", d)
            for d in ("trajectories_v5", "trajectories_v6", "trajectories_v7", "trajectories_v8", "trajectories_v9")
            if os.path.isdir(os.path.join(_cache_env.WORKSPACE, "ai_trainer", d))
        ]
    manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.isfile(manifest_path) else {}

    primary_docs = {}
    all_docs = []
    skipped_low_q = 0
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
            win_entry = traj[w_idx]
            cfg = win_entry.get("config", {})
            if cfg.get("engine") != "seed_sfz":
                continue
            seed_name = cfg.get("seed_instrument", "none")
            if seed_name not in sm.SEED_TO_IDX:
                continue
            cleaned_wav = win_entry.get("cleaned_wav")
            if not cleaned_wav or not os.path.isfile(cleaned_wav):
                continue

            m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
            if m_entry.get("status") == "bleed_exclude":
                skipped_low_q += 1
                continue
            is_verified = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)
            proto = d.get("protocol", "")
            is_gemini = proto in ("deep_v7_gemini_audio", "deep_v8_gemini_audio", "deep_v9_gemini_audio")
            is_v9_local = proto == "deep_v9_local_dsp"
            best_ms = float(d.get("best_match_score", 0.0))
            best_ls = float(d.get("best_local_score", 0.0))
            best_clap = float(win_entry.get("local_metrics", {}).get("clap_sim") or 0.0)

            if is_gemini:
                passes_q = (best_ms >= 5.5) or (is_verified and best_ms >= 4.0)
            elif is_v9_local:
                passes_q = is_verified and (best_ls >= 45.0 or best_clap >= 0.55)
            else:
                passes_q = (best_ms >= 5.5 and best_ls >= 55.0) or (is_verified and best_clap >= 0.65)
            if not passes_q:
                skipped_low_q += 1
                continue

            all_docs.append(d)
            key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
            # Priority: Gemini native audio (2) > converged (1) > v9 local verified (1) > legacy (0)
            proto_tier = 2 if is_gemini else (1 if is_v9_local else 0)
            rank = (proto_tier, 1 if d.get("converged") else 0, best_ms, best_ls, d_idx)
            if key not in primary_docs or rank > primary_docs[key][0]:
                primary_docs[key] = (rank, d)

    keys = sorted(primary_docs.keys())
    print(f"[v9 cache] Extracting 3-window acoustic + CLAP features for {len(keys)} unique real trajectories...", flush=True)
    cs._get_clap()

    wav_to_feats = {}
    unique_wavs = sorted({primary_docs[k][1]["trajectory"][int(primary_docs[k][1].get("winner_idx", 0))]["cleaned_wav"] for k in keys})
    for idx_w, wp in enumerate(unique_wavs, 1):
        wav_to_feats[wp] = _extract_multi_windows_raw(wp, n_win=n_win)
        if idx_w % 15 == 0 or idx_w == len(unique_wavs):
            print(f"  wavs extracted: {idx_w}/{len(unique_wavs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    N = len(keys)
    ac_arr = np.zeros((N, n_win, sm.ACOUSTIC_DIM), dtype=np.float32)
    clap_arr = np.zeros((N, n_win, sm.CLAP_DIM), dtype=np.float32)
    n_win_arr = np.zeros(N, dtype=np.int32)
    ys_arr = np.zeros(N, dtype=np.int64)
    yp_arr = np.zeros((N, len(sm.PARAM_NAMES)), dtype=np.float32)
    kb_arr = np.zeros((N, sm.KB_DIM), dtype=np.float32)
    qw_arr = np.zeros(N, dtype=np.float32)
    smask_arr = np.zeros(N, dtype=np.float32)
    is_gem_arr = np.zeros(N, dtype=np.bool_)
    songs_arr, stems_arr, kbs_arr, protos_arr = [], [], [], []
    bms_arr = np.zeros(N, dtype=np.float32)
    bls_arr = np.zeros(N, dtype=np.float32)

    key_to_idx = {}
    for i, key in enumerate(keys):
        key_to_idx[key] = i
        d = primary_docs[key][1]
        traj = d["trajectory"]
        w_idx = int(d.get("winner_idx", 0))
        we = traj[w_idx]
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

        feats = wav_to_feats[we["cleaned_wav"]]
        n_win_arr[i] = len(feats)
        for wj, (ac_w, ce_w) in enumerate(feats):
            ac_arr[i, wj] = ac_w
            clap_arr[i, wj] = ce_w
        ys_arr[i] = sm.SEED_TO_IDX[seed_name]
        yp_arr[i] = sm.encode_params(cfg["sfz"], seed_name)
        kb_arr[i] = sm.KB_TO_OH.get(d.get("keyboard", "right"), sm.KB_TO_OH["right"])
        qw_arr[i] = q_weight
        smask_arr[i] = 1.0 if is_verified else 0.0
        is_gem_arr[i] = is_gem
        songs_arr.append(d.get("song", ""))
        stems_arr.append(d.get("stem", "other"))
        kbs_arr.append(d.get("keyboard", "right"))
        protos_arr.append(proto)
        bms_arr[i] = best_ms
        bls_arr[i] = best_ls

    # Harvest parameter preference pairs indexed by primary trajectory index (for leak-free CV splitting)
    pref_tid, pref_w, pref_l, pref_gap = [], [], [], []
    for d in all_docs:
        key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
        if key not in key_to_idx:
            continue
        tid = key_to_idx[key]
        traj = d["trajectory"]
        w_idx = int(d.get("winner_idx", 0))
        we = traj[w_idx]
        cfg = we["config"]
        seed_name = cfg["seed_instrument"]
        yp_win = sm.encode_params(cfg["sfz"], seed_name)
        win_ls = float(we.get("local_metrics", {}).get("local_score", 0.0))
        win_ms = float(we.get("match_score", 0.0))

        for idx_i, entry in enumerate(traj):
            if idx_i == w_idx:
                continue
            l_cfg = entry.get("config", {})
            if l_cfg.get("seed_instrument") != seed_name:
                continue
            yp_lose = sm.encode_params(l_cfg["sfz"], seed_name)
            if np.linalg.norm(yp_win - yp_lose) < 1e-4:
                continue
            lose_ls = float(entry.get("local_metrics", {}).get("local_score", 0.0))
            lose_ms = float(entry.get("match_score", 0.0))
            gap = max(0.05, (win_ms - lose_ms) * 0.25 + max(0.0, win_ls - lose_ls) * 0.02)
            pref_tid.append(tid)
            pref_w.append(yp_win)
            pref_l.append(yp_lose)
            pref_gap.append(float(np.clip(gap, 0.2, 2.0)))

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(
        out_npz,
        ac=ac_arr,
        clap=clap_arr,
        n_win=n_win_arr,
        y_seed=ys_arr,
        y_param=yp_arr,
        kb_oh=kb_arr,
        q_weight=qw_arr,
        s_mask=smask_arr,
        is_gemini=is_gem_arr,
        songs=np.array(songs_arr),
        stems=np.array(stems_arr),
        keyboards=np.array(kbs_arr),
        protocols=np.array(protos_arr),
        best_match_score=bms_arr,
        best_local_score=bls_arr,
        pref_tid=np.array(pref_tid, dtype=np.int64),
        pref_w=np.stack(pref_w).astype(np.float32) if pref_w else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        pref_l=np.stack(pref_l).astype(np.float32) if pref_l else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        pref_gap=np.array(pref_gap, dtype=np.float32),
    )

    seed_counts = {sm.SEED_VOCAB[c]: int(np.sum(ys_arr == c)) for c in range(len(sm.SEED_VOCAB))}
    meta = {
        "n_trajectories": int(N),
        "n_songs": int(len(set(songs_arr))),
        "n_gemini_trajectories": int(is_gem_arr.sum()),
        "n_verified_trajectories": int((smask_arr > 0.5).sum()),
        "n_pref_pairs": int(len(pref_tid)),
        "skipped_low_q": int(skipped_low_q),
        "seed_counts": seed_counts,
        "traj_dirs": [os.path.basename(d) for d in traj_dirs],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cache_npz": os.path.abspath(out_npz),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles-only", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--n-phrases", type=int, default=8)
    args = ap.parse_args()
    if not args.cache_only:
        build_seed_neutral_profiles(n_phrases=args.n_phrases)
    if not args.profiles_only:
        build_real_trajectory_cache()
