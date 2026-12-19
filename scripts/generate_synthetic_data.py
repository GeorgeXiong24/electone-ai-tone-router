"""Synthetic ground-truth dataset generator for Phase 1.2 Student pretraining."""
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import audio_features as af  # noqa: E402
import clap_scorer  # noqa: E402
import native_render as nr  # noqa: E402
import student_model as sm  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
TMP_DIR = os.path.join(_cache_env.CACHE_ROOT, "synth_tmp")
OUT_NPZ = os.path.join(DATASET_DIR, "synthetic_phase12.npz")
OUT_META = os.path.join(DATASET_DIR, "synthetic_phase12_meta.json")
OUT_NPZ_V7 = os.path.join(DATASET_DIR, "synthetic_v7.npz")
OUT_META_V7 = os.path.join(DATASET_DIR, "synthetic_v7_meta.json")
OUT_NPZ_V8 = os.path.join(DATASET_DIR, "synthetic_v8.npz")
OUT_META_V8 = os.path.join(DATASET_DIR, "synthetic_v8_meta.json")

SEED_REGISTER = {
    "piano": (48, 79, "right", 0.55),
    "electric_piano": (48, 76, "right", 0.65),
    "acoustic_guitar": (40, 67, "left", 0.50),
    "electric_guitar": (40, 74, "left", 0.55),
    "bass": (28, 48, "pedal", 0.75),
    "violin": (57, 81, "right", 0.85),
    "strings_ensemble": (52, 84, "right", 0.90),
    "flute": (60, 84, "right", 0.85),
    "saxophone": (52, 74, "right", 0.80),
    "trumpet": (55, 82, "right", 0.85),
    "organ": (42, 84, "right", 0.90),
}

_CHORDAL_SEEDS = {"piano", "electric_piano", "acoustic_guitar", "electric_guitar", "strings_ensemble", "organ"}


def _random_phrase(rng, lo_midi, hi_midi, note_dur, polyphonic=False):
    """Generate a ~3.2 s randomized musical phrase (mono or chordal) inside [lo_midi, hi_midi]."""
    events = []
    t = 0.0
    step = max(0.32, note_dur * 0.85)
    while t < 2.85:
        m = int(rng.integers(lo_midi, hi_midi + 1))
        vel = float(rng.uniform(0.65, 0.98))
        events.append((t, note_dur, m, vel))
        if polyphonic:
            intervals = [3, 4, 5, 7, 12]
            n_extra = int(rng.integers(1, 3))
            chosen = rng.choice(intervals, size=n_extra, replace=False)
            for iv in chosen:
                m2 = m + int(iv)
                if lo_midi <= m2 <= hi_midi:
                    events.append((t, note_dur, m2, float(vel * rng.uniform(0.75, 0.95))))
        t += step
    return events


def _random_sfz_cfg(rng, seed_name, seed_info):
    sfz_cfg = dict(vcs.DEFAULT_CONFIG["sfz"])
    lo_cut, hi_cut = sm._effective_bounds("cutoff_hz", seed_name)
    sfz_cfg["cutoff_hz"] = float(2.0 ** rng.uniform(np.log2(lo_cut), np.log2(hi_cut)))
    hpf_hi = 100.0 if seed_name == "bass" else 320.0
    sfz_cfg["hpf_hz"] = float(2.0 ** rng.uniform(np.log2(20.0), np.log2(hpf_hi)))
    sfz_cfg["fil_veltrack"] = float(rng.uniform(0.0, 3200.0))
    sfz_cfg["amp_veltrack"] = float(rng.uniform(20.0, 90.0))
    sfz_cfg["ampeg_attack"] = float(rng.uniform(0.002, 0.055))
    sfz_cfg["ampeg_release"] = float(rng.uniform(0.15, 0.90))
    for eq_k in ("eq1_db", "eq2_db", "eq3_db"):
        elo, ehi = sm._effective_bounds(eq_k, seed_name)
        sfz_cfg[eq_k] = float(rng.uniform(elo, ehi))
    for eqf_k in ("eq1_freq", "eq2_freq", "eq3_freq"):
        flo, fhi = sm._effective_bounds(eqf_k, seed_name)
        sfz_cfg[eqf_k] = float(2.0 ** rng.uniform(np.log2(flo), np.log2(fhi)))
    sfz_cfg["lfo_vibrato_cents"] = 0.0
    sfz_cfg["resonance"] = float(rng.uniform(0.0, 2.5))
    return sfz_cfg


def _load_bleed_pool(max_songs=10):
    import librosa
    pool = []
    stems_root = os.path.join(_cache_env.WORKSPACE, "stems")
    if not os.path.isdir(stems_root):
        return pool
    songs = sorted(s for s in os.listdir(stems_root) if os.path.isdir(os.path.join(stems_root, s)) and not s.startswith("."))
    # Prioritize diverse songs including 韦礼安 - 女孩
    chosen = []
    if "韦礼安 - 女孩" in songs:
        chosen.append("韦礼安 - 女孩")
    for s in songs:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) >= max_songs:
            break
    for song in chosen:
        stem_dir = os.path.join(stems_root, song)
        for name in ("drums", "vocals"):
            for ext in (".flac", ".wav"):
                p = os.path.join(stem_dir, f"{name}{ext}")
                if os.path.isfile(p):
                    y, _ = librosa.load(p, sr=22050, mono=True, duration=30.0)
                    if len(y) > 4096 and float(np.sqrt(np.mean(y ** 2))) > 0.005:
                        pool.append(y.astype(np.float64))
                    break
    return pool


def main(n_per_seed=140, max_workers=6, with_clap=False, out_npz=None, out_meta=None):
    import librosa
    t0 = time.perf_counter()
    out_npz = out_npz or (OUT_NPZ_V7 if with_clap else OUT_NPZ)
    out_meta = out_meta or (OUT_META_V7 if with_clap else OUT_META)
    os.makedirs(DATASET_DIR, exist_ok=True)
    if os.path.isdir(TMP_DIR):
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    registry = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    bleed_pool = _load_bleed_pool()
    if with_clap:
        # Warm-load CLAP on GPU before launching worker threads
        clap_scorer._get_clap()

    rng_master = np.random.default_rng(42)
    jobs = []
    for seed_name in sm.SEED_VOCAB:
        for k in range(n_per_seed):
            jobs.append((seed_name, k, int(rng_master.integers(0, 2**31 - 1))))

    def worker(job):
        seed_name, k, sub_seed = job
        rng = np.random.default_rng(sub_seed)
        seed_info = registry[seed_name]
        lo_m, hi_m, kb_role, note_dur = SEED_REGISTER[seed_name]
        sfz_cfg = _random_sfz_cfg(rng, seed_name, seed_info)
        poly = (seed_name in _CHORDAL_SEEDS) and (rng.random() < 0.50)
        events = _random_phrase(rng, lo_m, hi_m, note_dur, polyphonic=poly)

        tag = f"{seed_name}_{k:03d}"
        sfz_path = os.path.join(TMP_DIR, f"{tag}.sfz")
        wav_path = os.path.join(TMP_DIR, f"{tag}.wav")
        try:
            vcs._write_seed_sfz_from_cfg(
                sfz_path, seed_info["sfz_path"], sfz_cfg, kb_role,
                volume_db=float(seed_info.get("volume_db", 0.0)),
            )
            nr.render_sfz(sfz_path, events, wav_path, sr=22050)
            y, _ = librosa.load(wav_path, sr=22050, mono=True)
            y = y.astype(np.float32)

            # Domain randomization: Reverb (70%) + Compressor (50%)
            try:
                from pedalboard import Reverb, Compressor
                if rng.random() < 0.70:
                    rev = Reverb(
                        room_size=float(rng.uniform(0.15, 0.65)),
                        damping=float(rng.uniform(0.30, 0.80)),
                        wet_level=float(rng.uniform(0.05, 0.28)),
                        dry_level=1.0,
                    )
                    y = rev(y, 22050)
                if rng.random() < 0.50:
                    comp = Compressor(
                        threshold_db=float(rng.uniform(-24.0, -10.0)),
                        ratio=float(rng.uniform(1.5, 4.0)),
                    )
                    y = comp(y, 22050)
            except Exception:
                pass

            y = y.astype(np.float64)
            rms_sig = float(np.sqrt(np.mean(y ** 2))) + 1e-12

            # 60% realistic stem-bleed augmentation (-18 to -30 dB SNR)
            if bleed_pool and rng.random() < 0.60:
                b_src = bleed_pool[int(rng.integers(0, len(bleed_pool)))]
                if len(b_src) > len(y):
                    i0 = int(rng.integers(0, len(b_src) - len(y)))
                    b_seg = b_src[i0:i0 + len(y)]
                else:
                    b_seg = np.pad(b_src, (0, len(y) - len(b_src)))
                rms_b = float(np.sqrt(np.mean(b_seg ** 2))) + 1e-12
                snr_db = float(rng.uniform(18.0, 30.0))
                gain_b = (rms_sig / rms_b) * (10.0 ** (-snr_db / 20.0))
                y = y + gain_b * b_seg

            feat = af.extract_features(y, sr=22050)
            clap_emb = None
            if with_clap:
                clap_emb = clap_scorer.audio_embedding(y.astype(np.float32), sr=22050)
                if clap_emb is None:
                    clap_emb = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            y_seed = sm.SEED_TO_IDX[seed_name]
            y_param = sm.encode_params(sfz_cfg, seed_name)
            kb_oh = sm.KB_TO_OH[kb_role]
            return feat, clap_emb, y_seed, y_param, kb_oh
        finally:
            for p in (sfz_path, wav_path):
                if os.path.isfile(p):
                    os.unlink(p)

    X_list, xc_list, ys_list, yp_list, kb_list = [], [], [], [], []
    print(f"Generating {len(jobs)} synthetic ground-truth pairs (with_clap={with_clap}, {max_workers} workers)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, res in enumerate(ex.map(worker, jobs)):
            feat, c_emb, ys, yp, kb = res
            X_list.append(feat)
            if with_clap:
                xc_list.append(c_emb)
            ys_list.append(ys)
            yp_list.append(yp)
            kb_list.append(kb)
            if (i + 1) % 70 == 0 or (i + 1) == len(jobs):
                print(f"  progress: {i + 1}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    X = np.stack(X_list).astype(np.float32)
    y_seed = np.array(ys_list, dtype=np.int64)
    y_params = np.stack(yp_list).astype(np.float32)
    kb_role = np.stack(kb_list).astype(np.float32)

    assert not np.isnan(X).any(), "NaNs in X"
    assert not np.isnan(y_params).any(), "NaNs in y_params"

    save_kwargs = dict(X=X, y_seed=y_seed, y_params=y_params, kb_role=kb_role)
    if with_clap:
        X_clap = np.stack(xc_list).astype(np.float32)
        assert not np.isnan(X_clap).any(), "NaNs in X_clap"
        save_kwargs["X_clap"] = X_clap
    np.savez_compressed(out_npz, **save_kwargs)
    meta = {
        "n_samples": int(len(X)),
        "n_per_seed": n_per_seed,
        "with_clap": bool(with_clap),
        "seed_vocab": sm.SEED_VOCAB,
        "param_names": sm.PARAM_NAMES,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "npz_path": os.path.abspath(out_npz),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-seed", type=int, default=140)
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--with-clap", action="store_true")
    ap.add_argument("--out-npz", default="")
    ap.add_argument("--out-meta", default="")
    args = ap.parse_args()
    main(
        n_per_seed=args.n_per_seed,
        max_workers=args.max_workers,
        with_clap=args.with_clap,
        out_npz=args.out_npz or None,
        out_meta=args.out_meta or None,
    )
