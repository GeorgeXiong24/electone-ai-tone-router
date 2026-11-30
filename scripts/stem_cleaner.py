"""Lightweight stem cleaner & anchor anomaly filter (Phase 1.0).

Removes cross-stem bleed (drums/vocals leaking into melodic/harmonic stems),
suppresses leaked percussive hits via HPSS, gates anomaly/noise-dominated frames,
and rejects outlier anchor takes via median + MAD.
"""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402
import tone_paths  # noqa: E402


def _load_stem_audio(stem_dir, name, sr=tc.SR):
    """Load <name>.flac or <name>.wav as mono float64 at `sr`."""
    import librosa
    for ext in (".flac", ".wav"):
        p = os.path.join(stem_dir, f"{name}{ext}")
        if os.path.isfile(p):
            y, _ = librosa.load(p, sr=sr, mono=True)
            return y.astype(np.float64), p
    return None, None


def clean_stem(stem_dir, target_stem, *, bleed_strength=0.5,
               hpss_keep_percussive=0.35, mad_thresh=2.5, out_dir=None,
               song_name=None):
    """Clean a separated instrument stem and write cleaned WAV + JSON report.

    Parameters
    ----------
    stem_dir : str
        Directory containing separated stems (e.g. guitar.flac, drums.flac, vocals.flac).
    target_stem : str
        Target stem name without extension (e.g. "guitar", "bass", "piano").
    bleed_strength : float
        Cross-stem bleed suppression strength in [0.0, 0.9].
    hpss_keep_percussive : float
        Fraction of HPSS percussive component to retain in [0.0, 1.0].
    mad_thresh : float
        MAD threshold recorded in report for downstream anchor outlier filtering.
    """
    import librosa
    import soundfile as sf

    bleed_strength = float(np.clip(bleed_strength, 0.0, 0.9))
    hpss_keep_percussive = float(np.clip(hpss_keep_percussive, 0.0, 1.0))

    y_raw, src_path = _load_stem_audio(stem_dir, target_stem, sr=tc.SR)
    if y_raw is None:
        raise FileNotFoundError(f"Stem '{target_stem}' not found in {stem_dir}")

    n_samples = len(y_raw)
    n_fft = 2048
    hop = 512

    S_target = librosa.stft(y_raw, n_fft=n_fft, hop_length=hop)
    mag_t = np.abs(S_target)
    phase_t = np.angle(S_target)

    # 1. Cross-stem Wiener/ratio bleed mask from interfering stems
    interf_mag = np.zeros_like(mag_t)
    used_interferers = []
    for interf_name in ("drums", "vocals"):
        if interf_name == target_stem:
            continue
        y_i, _ = _load_stem_audio(stem_dir, interf_name, sr=tc.SR)
        if y_i is not None:
            if len(y_i) < n_samples:
                y_i = np.pad(y_i, (0, n_samples - len(y_i)))
            else:
                y_i = y_i[:n_samples]
            S_i = librosa.stft(y_i, n_fft=n_fft, hop_length=hop)
            interf_mag += np.abs(S_i)
            used_interferers.append(interf_name)

    if used_interferers and bleed_strength > 0.0:
        eps = 1e-8
        ratio = (mag_t ** 2) / (mag_t ** 2 + (bleed_strength * interf_mag) ** 2 + eps)
        # Floor at 0.08 to avoid musical noise holes
        mask = np.clip(ratio, 0.08, 1.0)
        y_debleed = librosa.istft(mag_t * mask * np.exp(1j * phase_t),
                                  hop_length=hop, length=n_samples)
        bleed_mask_mean = float(mask.mean())
    else:
        y_debleed = y_raw.copy()
        bleed_mask_mean = 1.0

    # 2. HPSS transient control
    y_h, y_p = librosa.effects.hpss(y_debleed)
    y_hpss = y_h + hpss_keep_percussive * y_p

    # 3. Segment gating (silence + high-flatness anomaly suppression)
    rms_frames = librosa.feature.rms(y=y_hpss, frame_length=n_fft, hop_length=hop)[0]
    flat_frames = librosa.feature.spectral_flatness(y=y_hpss, n_fft=n_fft, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms_frames + 1e-12)
    bad_frames = (rms_db < -48.0) | (flat_frames > 0.45)
    n_frames = len(rms_frames)
    rejected_pct = float(100.0 * np.sum(bad_frames) / max(1, n_frames))

    frame_gain = np.where(bad_frames, 0.05, 1.0)
    # Smooth gain over ~5 frames (~58 ms) to avoid clicks
    k_smooth = np.ones(5, dtype=np.float64) / 5.0
    frame_gain = np.convolve(frame_gain, k_smooth, mode="same")
    sample_times = librosa.frames_to_samples(np.arange(n_frames), hop_length=hop)
    gain_env = np.interp(np.arange(n_samples), sample_times, frame_gain)
    y_clean = y_hpss * gain_env

    # Normalize safely if clipping
    peak = float(np.abs(y_clean).max())
    if peak > 0.98:
        y_clean = y_clean * (0.95 / peak)

    # Metrics
    raw_rms = float(np.sqrt(np.mean(y_raw ** 2)) + 1e-12)
    clean_rms = float(np.sqrt(np.mean(y_clean ** 2)) + 1e-12)
    energy_delta_db = 20.0 * float(np.log10(clean_rms / raw_rms))

    if out_dir is None:
        slug = tone_paths.song_slug(song_name or os.path.basename(os.path.abspath(stem_dir)))
        out_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "cleaned", slug)
    os.makedirs(out_dir, exist_ok=True)

    out_wav = os.path.join(out_dir, f"cleaned_{target_stem}.wav")
    sf.write(out_wav, y_clean.astype(np.float32), tc.SR, subtype="PCM_16")

    report = {
        "source_path": os.path.abspath(src_path),
        "cleaned_wav": os.path.abspath(out_wav),
        "target_stem": target_stem,
        "interferers_masked": used_interferers,
        "bleed_strength": bleed_strength,
        "hpss_keep_percussive": hpss_keep_percussive,
        "mad_thresh": float(mad_thresh),
        "bleed_mask_mean": round(bleed_mask_mean, 4),
        "energy_delta_db": round(energy_delta_db, 2),
        "active_ratio": round(1.0 - (rejected_pct / 100.0), 4),
        "rejected_frame_pct": round(rejected_pct, 2),
        "duration_s": round(n_samples / float(tc.SR), 3),
    }
    report_path = os.path.join(out_dir, f"clean_report_{target_stem}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    report["report_path"] = os.path.abspath(report_path)
    return report


def _anchor_feature_vec(anchor):
    """Extract a compact numeric feature vector from an anchor dict."""
    for key in ("timbre_vec", "mfcc", "ltas", "band_db"):
        if key in anchor and anchor[key] is not None:
            v = np.asarray(anchor[key], dtype=np.float64).ravel()
            if v.size > 0:
                return v
    f0 = float(anchor.get("f0", 220.0) or 220.0)
    cent = float(anchor.get("centroid", 1000.0) or 1000.0)
    att = float(anchor.get("attack_ms", 20.0) or 20.0)
    harm = float(anchor.get("comb_score", anchor.get("harmonic_ratio", 0.5)) or 0.5)
    return np.array([cent / max(f0, 20.0), att / 50.0, harm], dtype=np.float64)


def filter_outlier_anchors(anchors, mad_thresh=2.5):
    """Reject outlier anchors whose timbre vector deviates > mad_thresh * MAD.

    Always keeps at least 2 anchors if 2+ were provided.
    """
    if not anchors or len(anchors) <= 2:
        return list(anchors), []

    vecs = np.vstack([_anchor_feature_vec(a) for a in anchors])
    med = np.median(vecs, axis=0)
    dists = np.linalg.norm(vecs - med, axis=1)
    med_d = float(np.median(dists))
    mad = float(np.median(np.abs(dists - med_d))) + 1e-6
    cutoff = med_d + float(mad_thresh) * 1.4826 * mad

    kept, dropped = [], []
    for a, d in zip(anchors, dists):
        if d <= cutoff:
            kept.append(a)
        else:
            dropped.append(a)

    if len(kept) < 2:
        order = np.argsort(dists)
        kept = [anchors[i] for i in order[:2]]
        dropped = [anchors[i] for i in order[2:]]
    return kept, dropped


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clean separated stem and report bleed/anomalies.")
    ap.add_argument("--song", required=True, help="Song folder name under workspace/stems/")
    ap.add_argument("--stem", required=True, help="Stem name (e.g. guitar, bass, piano)")
    ap.add_argument("--bleed-strength", type=float, default=0.5)
    ap.add_argument("--hpss-keep", type=float, default=0.35)
    args = ap.parse_args()

    stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", args.song)
    rep = clean_stem(
        stem_dir,
        args.stem,
        bleed_strength=args.bleed_strength,
        hpss_keep_percussive=args.hpss_keep,
        song_name=args.song,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
