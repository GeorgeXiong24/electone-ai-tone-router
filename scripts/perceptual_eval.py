"""Local perceptual audio evaluator & multi-panel diagnostic PNG renderer (Phase 1.0).

Pure NumPy + librosa + zlib PNG writer (no matplotlib). Runs in ~0.2 s per pair.
"""
import argparse
import json
import os
import random
import struct
import sys
import zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402


def _load_active_slice(path, sr=22050, max_sec=5.0):
    """Load up to `max_sec` of the most active (loudest RMS) region of `path`."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) == 0:
        return np.zeros(int(sr * 1.0), dtype=np.float64)
    win = int(round(max_sec * sr))
    if len(y) <= win:
        return y.astype(np.float64)
    hop = max(1, int(0.5 * sr))
    best_i, best_e = 0, -1.0
    for i in range(0, len(y) - win + 1, hop):
        seg = y[i:i + win]
        e = float(np.mean(seg ** 2))
        if e > best_e:
            best_e = e
            best_i = i
    return y[best_i:best_i + win].astype(np.float64)


def _normalize_rms(y, target_rms=0.1):
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    return y * (target_rms / rms)


def _octave_band_ltas(y, sr, bands=None):
    if bands is None:
        bands = tc.OCTAVE_BANDS_HZ
    S = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    vals = []
    for fc in bands:
        lo, hi = fc / np.sqrt(2.0), fc * np.sqrt(2.0)
        sel = (freqs >= lo) & (freqs < hi)
        if np.any(sel):
            p = float(np.mean(S[sel] ** 2)) + 1e-18
            vals.append(10.0 * np.log10(p))
        else:
            vals.append(-120.0)
    vals = np.array(vals, dtype=np.float64)
    vals -= np.mean(vals)  # relative spectral shape
    return vals


def _spectral_tilt(bands, ltas_db):
    x = np.log2(np.asarray(bands, dtype=np.float64))
    x = x - x.mean()
    y = ltas_db - ltas_db.mean()
    denom = float(np.sum(x ** 2)) + 1e-12
    return float(np.sum(x * y) / denom)


def evaluate_pair(ref_wav, cand_wav, sr=22050):
    """Compute local waveform/spectral perceptual metrics between ref and cand."""
    import librosa
    import soundfile as sf

    # Check raw peak clipping on candidate
    cand_raw, _ = sf.read(cand_wav, dtype="float32", always_2d=False)
    cand_peak = float(np.abs(cand_raw).max()) + 1e-12
    cand_peak_dbfs = 20.0 * float(np.log10(cand_peak))
    clipping = cand_peak >= 0.99

    y_ref = _normalize_rms(_load_active_slice(ref_wav, sr=sr, max_sec=5.0))
    y_cand = _normalize_rms(_load_active_slice(cand_wav, sr=sr, max_sec=5.0))
    n = min(len(y_ref), len(y_cand))
    y_ref, y_cand = y_ref[:n], y_cand[:n]

    # 1. Multi-resolution STFT log-magnitude L1 & spectral convergence
    mr_l1, mr_sc = [], []
    for n_fft in (512, 2048, 8192):
        if n < n_fft:
            continue
        hop = n_fft // 4
        Sr = np.abs(librosa.stft(y_ref, n_fft=n_fft, hop_length=hop)) + 1e-6
        Sc = np.abs(librosa.stft(y_cand, n_fft=n_fft, hop_length=hop)) + 1e-6
        # Compare sorted/averaged temporal distributions to avoid phase/timing misalignment penalty
        mr_l1.append(float(np.mean(np.abs(np.log(Sc.mean(axis=1)) - np.log(Sr.mean(axis=1))))))
        mr_sc.append(float(np.linalg.norm(Sc.mean(axis=1) - Sr.mean(axis=1)) / (np.linalg.norm(Sr.mean(axis=1)) + 1e-8)))

    mr_stft_l1 = float(np.mean(mr_l1)) if mr_l1 else 2.0
    mr_stft_sc = float(np.mean(mr_sc)) if mr_sc else 1.0

    # 2. Octave-band LTAS delta
    bands = tc.OCTAVE_BANDS_HZ
    ltas_r = _octave_band_ltas(y_ref, sr, bands)
    ltas_c = _octave_band_ltas(y_cand, sr, bands)
    band_delta = ltas_c - ltas_r
    ltas_mae_db = float(np.mean(np.abs(band_delta)))

    # 3. Centroid ratio & spectral tilt delta
    c_ref = float(librosa.feature.spectral_centroid(y=y_ref, sr=sr).mean()) + 1e-6
    c_cand = float(librosa.feature.spectral_centroid(y=y_cand, sr=sr).mean()) + 1e-6
    centroid_ratio = c_cand / c_ref
    tilt_delta = _spectral_tilt(bands, ltas_c) - _spectral_tilt(bands, ltas_r)

    # 4. RMS envelope attack/decay distribution correlation
    env_r = np.sort(librosa.feature.rms(y=y_ref, frame_length=1024, hop_length=256)[0])
    env_c = np.sort(librosa.feature.rms(y=y_cand, frame_length=1024, hop_length=256)[0])
    m = min(len(env_r), len(env_c))
    if m > 4 and np.std(env_r[:m]) > 1e-9 and np.std(env_c[:m]) > 1e-9:
        env_corr = float(np.corrcoef(env_r[:m], env_c[:m])[0, 1])
    else:
        env_corr = 0.0

    # Composite local_score (0..100, higher = closer)
    score = 100.0
    score -= min(35.0, ltas_mae_db * 4.0)
    score -= min(25.0, mr_stft_l1 * 12.0)
    score -= min(15.0, abs(np.log2(max(centroid_ratio, 0.1))) * 15.0)
    score -= min(10.0, abs(tilt_delta) * 2.0)
    score -= min(15.0, max(0.0, 1.0 - env_corr) * 15.0)
    if clipping:
        score -= 20.0
    score = float(np.clip(score, 0.0, 100.0))

    return {
        "local_score": round(score, 2),
        "ltas_mae_db": round(ltas_mae_db, 2),
        "band_delta_db": {str(int(b)): round(float(d), 2) for b, d in zip(bands, band_delta)},
        "mr_stft_l1": round(mr_stft_l1, 3),
        "mr_stft_sc": round(mr_stft_sc, 3),
        "centroid_ref_hz": round(c_ref, 1),
        "centroid_cand_hz": round(c_cand, 1),
        "centroid_ratio": round(centroid_ratio, 3),
        "tilt_delta_db_per_oct": round(tilt_delta, 2),
        "env_corr": round(env_corr, 3),
        "peak_dbfs": round(cand_peak_dbfs, 2),
        "clipping": bool(clipping),
    }


def _write_png_rgb(rgb, out_png):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack("!I", len(data)) + tag + data +
                struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 6)) +
           chunk(b"IEND", b""))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    with open(out_png, "wb") as f:
        f.write(png)
    return out_png


def _mel_panel(y, sr=22050):
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=256,
                                       n_mels=112, fmin=40, fmax=10000)
    S_db = librosa.power_to_db(S, ref=np.max)
    norm = np.clip((S_db + 80.0) / 80.0, 0.0, 1.0)
    arr = (np.flipud(norm) * 255.0).astype(np.uint8)
    rgb = np.stack([
        arr,
        np.clip(arr * 0.72, 0, 255).astype(np.uint8),
        np.clip(255 - arr * 0.65, 0, 255).astype(np.uint8),
    ], axis=-1)
    return rgb


def _ltas_strip(y_ref, y_cand, w, sr=22050, h=48):
    """Bottom diagnostic strip: octave-band LTAS delta bars + RMS trace."""
    strip = np.full((h, w, 3), 24, dtype=np.uint8)
    bands = tc.OCTAVE_BANDS_HZ
    delta = _octave_band_ltas(y_cand, sr, bands) - _octave_band_ltas(y_ref, sr, bands)
    mid_y = h // 2
    strip[mid_y, :, :] = 90
    bar_w = max(8, w // (len(bands) + 1))
    for i, d in enumerate(delta):
        x0 = int((i + 0.5) * (w / len(bands))) - bar_w // 3
        x1 = min(w, x0 + (2 * bar_w) // 3)
        px = int(np.clip(abs(d) / 10.0, 0.0, 1.0) * (mid_y - 4))
        if d >= 0:
            strip[mid_y - px:mid_y, max(0, x0):x1] = [240, 140, 50]  # bright/excess
        else:
            strip[mid_y:mid_y + px, max(0, x0):x1] = [70, 170, 240]  # dark/deficit
    return strip


def render_diagnostic_png(ref_wav, cand_wav, out_png, *,
                          blind_b_wav=None, randomize_order=False, sr=22050):
    """Render a multi-panel Mel spectrogram + LTAS delta PNG for Qwen Vision."""
    y_ref = _normalize_rms(_load_active_slice(ref_wav, sr=sr, max_sec=4.5))
    y_a = _normalize_rms(_load_active_slice(cand_wav, sr=sr, max_sec=4.5))

    p_ref = _mel_panel(y_ref, sr=sr)

    if blind_b_wav is None:
        p_a = _mel_panel(y_a, sr=sr)
        w = min(p_ref.shape[1], p_a.shape[1])
        sep = np.full((6, w, 3), 235, dtype=np.uint8)
        strip = _ltas_strip(y_ref, y_a, w, sr=sr, h=48)
        combo = np.vstack([p_ref[:, :w], sep, p_a[:, :w], sep, strip])
        _write_png_rgb(combo, out_png)
        return {"png_path": os.path.abspath(out_png), "mode": "absolute", "mapping": None}

    y_b = _normalize_rms(_load_active_slice(blind_b_wav, sr=sr, max_sec=4.5))
    items = [("cand_1", y_a), ("cand_2", y_b)]
    if randomize_order and random.random() < 0.5:
        items = [items[1], items[0]]
    mapping = {"A": items[0][0], "B": items[1][0]}

    p_1 = _mel_panel(items[0][1], sr=sr)
    p_2 = _mel_panel(items[1][1], sr=sr)
    w = min(p_ref.shape[1], p_1.shape[1], p_2.shape[1])
    sep = np.full((6, w, 3), 235, dtype=np.uint8)
    combo = np.vstack([p_ref[:, :w], sep, p_1[:, :w], sep, p_2[:, :w]])
    _write_png_rgb(combo, out_png)
    return {"png_path": os.path.abspath(out_png), "mode": "relative_ab", "mapping": mapping}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate ref vs candidate WAV and render diagnostic PNG.")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    metrics = evaluate_pair(args.ref, args.cand)
    png_info = render_diagnostic_png(args.ref, args.cand, args.out_png)
    print(json.dumps({"metrics": metrics, "png": png_info}, indent=2))
