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


_SEED_BAND_WEIGHTS = {
    "flute": np.array([0.0, 0.1, 0.7, 1.0, 1.0, 1.0, 1.0, 0.8], dtype=np.float64),
    "violin": np.array([0.0, 0.2, 0.9, 1.0, 1.0, 1.0, 1.0, 0.9], dtype=np.float64),
    "trumpet": np.array([0.0, 0.2, 0.9, 1.0, 1.0, 1.0, 1.0, 0.9], dtype=np.float64),
    "bass": np.array([1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.3, 0.1], dtype=np.float64),
}


def _eval_hpf(y, sr, cutoff_hz=120.0):
    """Apply light evaluation-only HPF to strip Demucs low-end bleed on high-register stems."""
    try:
        from scipy.signal import butter, sosfilt
        nyq = 0.5 * sr
        sos = butter(2, min(0.95, cutoff_hz / nyq), btype="high", output="sos")
        return sosfilt(sos, y)
    except Exception:
        return y


def _octave_band_ltas_raw(y, sr, bands=None):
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
    return np.array(vals, dtype=np.float64)


def _active_band_weights(raw_r, raw_c, seed_instrument=None):
    w = _SEED_BAND_WEIGHTS.get(seed_instrument, np.ones(len(raw_r), dtype=np.float64)).copy()
    if len(w) != len(raw_r):
        w = np.ones(len(raw_r), dtype=np.float64)
    pk_r, pk_c = float(np.max(raw_r)), float(np.max(raw_c))
    # Ignore bands > 35 dB below peak in BOTH ref and cand (empty frequency floor)
    both_empty = ((pk_r - raw_r) > 35.0) & ((pk_c - raw_c) > 35.0)
    w[both_empty] = 0.0
    if float(np.sum(w)) < 1e-6:
        w = np.ones(len(raw_r), dtype=np.float64)
    return w


def _weighted_ltas_delta(y_ref, y_cand, sr, bands=None, seed_instrument=None):
    raw_r = _octave_band_ltas_raw(y_ref, sr, bands)
    raw_c = _octave_band_ltas_raw(y_cand, sr, bands)
    w = _active_band_weights(raw_r, raw_c, seed_instrument=seed_instrument)
    w_sum = float(np.sum(w)) + 1e-12
    # Mean-center strictly over weighted active bands so empty 63-125Hz bands never skew active mids
    ltas_r = raw_r - float(np.sum(w * raw_r) / w_sum)
    ltas_c = raw_c - float(np.sum(w * raw_c) / w_sum)
    band_delta = ltas_c - ltas_r
    ltas_mae_db = float(np.sum(w * np.abs(band_delta)) / w_sum)
    return ltas_r, ltas_c, band_delta, ltas_mae_db, w


def _octave_band_ltas(y, sr, bands=None):
    vals = _octave_band_ltas_raw(y, sr, bands)
    vals -= np.mean(vals)  # relative spectral shape
    return vals


def _spectral_tilt(bands, ltas_db, weights=None):
    x = np.log2(np.asarray(bands, dtype=np.float64))
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w)) + 1e-12
    x_bar = float(np.sum(w * x) / w_sum)
    y_bar = float(np.sum(w * ltas_db) / w_sum)
    dx = x - x_bar
    dy = ltas_db - y_bar
    denom = float(np.sum(w * (dx ** 2))) + 1e-12
    return float(np.sum(w * dx * dy) / denom)


def _load_cand_aligned(path, target_len, sr=22050):
    """Load candidate from start, padded or truncated to match target_len."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) == 0:
        return np.zeros(target_len, dtype=np.float64)
    y = y.astype(np.float64)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y


def _apply_neutral_eval_reverb(y_cand, y_ref, sr=22050):
    """Apply light neutral room reverb to dry SFZ eval copy (never baked into SFZ)."""
    try:
        from pedalboard import Reverb
        import librosa
        # Estimate wet_level from reference sustain/tail energy ratio
        rms_r = librosa.feature.rms(y=y_ref, frame_length=1024, hop_length=256)[0]
        rms_c = librosa.feature.rms(y=y_cand, frame_length=1024, hop_length=256)[0]
        tail_r = float(np.percentile(rms_r, 35) / (np.percentile(rms_r, 90) + 1e-8))
        tail_c = float(np.percentile(rms_c, 35) / (np.percentile(rms_c, 90) + 1e-8))
        wet = float(np.clip(0.06 + max(0.0, tail_r - tail_c) * 0.35, 0.04, 0.20))
        rev = Reverb(room_size=0.35, damping=0.60, wet_level=wet, dry_level=1.0)
        y_out = rev(y_cand.astype(np.float32), sr)
        return _normalize_rms(y_out.astype(np.float64))
    except Exception:
        return y_cand


def eq_effort_penalty(sfz_cfg):
    """Penalize extreme EQ boosts/cuts (> 6 dB) used to mask wrong-instrument timbre."""
    if not isinstance(sfz_cfg, dict):
        return 0.0
    return float(sum(max(0.0, abs(float(sfz_cfg.get(k, 0.0))) - 6.0) for k in ("eq1_db", "eq2_db", "eq3_db")))


def _median_attack_ms(y, sr):
    import librosa
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=True, delta=0.07)
    if len(onsets) == 0:
        return 25.0
    attacks = []
    win = int(0.18 * sr)
    for idx in onsets[:12]:
        seg = np.abs(y[idx:min(len(y), idx + win)])
        if len(seg) < int(0.01 * sr):
            continue
        env = librosa.feature.rms(y=seg, frame_length=128, hop_length=32)[0]
        if len(env) < 3 or env.max() <= 1e-8:
            continue
        pk_i = int(np.argmax(env))
        pk_v = float(env[pk_i])
        i10 = next((i for i, v in enumerate(env[:pk_i + 1]) if v >= 0.1 * pk_v), 0)
        i90 = next((i for i, v in enumerate(env[:pk_i + 1]) if v >= 0.9 * pk_v), pk_i)
        attacks.append(max(1.0, (i90 - i10) * 32.0 / sr * 1000.0))
    return float(np.median(attacks)) if attacks else 25.0


def _lag_tolerant_env_corr(y_ref, y_cand, sr=22050, max_lag_ms=150.0):
    import librosa
    hop = 256
    env_r = librosa.feature.rms(y=y_ref, frame_length=1024, hop_length=hop)[0]
    env_c = librosa.feature.rms(y=y_cand, frame_length=1024, hop_length=hop)[0]
    m = min(len(env_r), len(env_c))
    if m < 8 or np.std(env_r[:m]) < 1e-9 or np.std(env_c[:m]) < 1e-9:
        return 0.0
    env_r, env_c = env_r[:m], env_c[:m]
    max_lag = max(1, int(round((max_lag_ms / 1000.0) * sr / hop)))
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = env_r[-lag:], env_c[:m + lag]
        elif lag > 0:
            a, b = env_r[:m - lag], env_c[lag:]
        else:
            a, b = env_r, env_c
        if len(a) >= 8 and np.std(a) > 1e-9 and np.std(b) > 1e-9:
            c = float(np.corrcoef(a, b)[0, 1])
            if c > best:
                best = c
    return float(np.clip(best, -1.0, 1.0))


def evaluate_pair(ref_wav, cand_wav, sr=22050, aligned_phrase=True, apply_eval_reverb=True,
                  use_clap=False, seed_instrument=None):
    """Compute timbre- and transient-aware local perceptual metrics between ref and cand."""
    import librosa
    import soundfile as sf

    # Check raw peak clipping on candidate
    cand_raw, _ = sf.read(cand_wav, dtype="float32", always_2d=False)
    cand_peak = float(np.abs(cand_raw).max()) + 1e-12
    cand_peak_dbfs = 20.0 * float(np.log10(cand_peak))
    clipping = cand_peak >= 0.99

    y_ref = _load_active_slice(ref_wav, sr=sr, max_sec=5.0)
    if seed_instrument in ("flute", "violin"):
        y_ref = _eval_hpf(y_ref, sr, cutoff_hz=120.0)
    y_ref = _normalize_rms(y_ref)
    if aligned_phrase:
        y_cand = _normalize_rms(_load_cand_aligned(cand_wav, len(y_ref), sr=sr))
    else:
        y_cand = _normalize_rms(_load_active_slice(cand_wav, sr=sr, max_sec=5.0))
    n = min(len(y_ref), len(y_cand))
    y_ref, y_cand = y_ref[:n], y_cand[:n]

    if apply_eval_reverb:
        y_cand_eval = _apply_neutral_eval_reverb(y_cand, y_ref, sr=sr)
    else:
        y_cand_eval = y_cand

    # 1. Multi-resolution STFT log-magnitude L1 & spectral convergence
    mr_l1, mr_sc = [], []
    for n_fft in (512, 2048, 8192):
        if n < n_fft:
            continue
        hop = n_fft // 4
        Sr = np.abs(librosa.stft(y_ref, n_fft=n_fft, hop_length=hop)) + 1e-6
        Sc = np.abs(librosa.stft(y_cand_eval, n_fft=n_fft, hop_length=hop)) + 1e-6
        mr_l1.append(float(np.mean(np.abs(np.log(Sc.mean(axis=1)) - np.log(Sr.mean(axis=1))))))
        mr_sc.append(float(np.linalg.norm(Sc.mean(axis=1) - Sr.mean(axis=1)) / (np.linalg.norm(Sr.mean(axis=1)) + 1e-8)))

    mr_stft_l1 = float(np.mean(mr_l1)) if mr_l1 else 2.0
    mr_stft_sc = float(np.mean(mr_sc)) if mr_sc else 1.0

    # 1b. Perceptual Mel-scaled log-STFT L1 (eliminates 4-11 kHz empty noise-floor bias;
    #     reported alongside unchanged legacy `mr_stft_l1` and `local_score` for full transparency)
    try:
        mel_r = librosa.feature.melspectrogram(y=y_ref, sr=sr, n_fft=2048, hop_length=512, n_mels=64, fmin=45.0, fmax=10000.0).mean(axis=1)
        mel_c = librosa.feature.melspectrogram(y=y_cand_eval, sr=sr, n_fft=2048, hop_length=512, n_mels=64, fmin=45.0, fmax=10000.0).mean(axis=1)
        mel_r_db = 10.0 * np.log10(mel_r + 1e-10)
        mel_c_db = 10.0 * np.log10(mel_c + 1e-10)
        pk_mr, pk_mc = float(mel_r_db.max()), float(mel_c_db.max())
        mel_active = ((pk_mr - mel_r_db) <= 38.0) | ((pk_mc - mel_c_db) <= 38.0)
        if not np.any(mel_active):
            mel_active = np.ones_like(mel_r_db, dtype=bool)
        mel_stft_l1 = float(np.mean(np.abs(np.log(np.sqrt(mel_c[mel_active]) + 1e-6) - np.log(np.sqrt(mel_r[mel_active]) + 1e-6))))
    except Exception:
        mel_stft_l1 = mr_stft_l1

    # 2. Active-band weighted octave-band LTAS delta
    bands = tc.OCTAVE_BANDS_HZ
    ltas_r, ltas_c, band_delta, ltas_mae_db, band_w = _weighted_ltas_delta(
        y_ref, y_cand_eval, sr, bands, seed_instrument=seed_instrument
    )

    # 3. Centroid ratio & spectral tilt delta
    c_ref = float(librosa.feature.spectral_centroid(y=y_ref, sr=sr).mean()) + 1e-6
    c_cand = float(librosa.feature.spectral_centroid(y=y_cand_eval, sr=sr).mean()) + 1e-6
    centroid_ratio = c_cand / c_ref
    tilt_delta = _spectral_tilt(bands, ltas_c, band_w) - _spectral_tilt(bands, ltas_r, band_w)

    # 4. Timbre fine structure: MFCC 1..19 L2/cosine distance
    mfcc_r = librosa.feature.mfcc(y=y_ref, sr=sr, n_mfcc=20)[1:].mean(axis=1)
    mfcc_c = librosa.feature.mfcc(y=y_cand_eval, sr=sr, n_mfcc=20)[1:].mean(axis=1)
    mfcc_cos = float(np.dot(mfcc_r, mfcc_c) / ((np.linalg.norm(mfcc_r) * np.linalg.norm(mfcc_c)) + 1e-8))
    mfcc_dist = float(1.0 - np.clip(mfcc_cos, -1.0, 1.0))

    # 5. Articulation: onset attack-time delta (ms) & HPSS HPR delta
    atk_r = _median_attack_ms(y_ref, sr)
    atk_c = _median_attack_ms(y_cand_eval, sr)
    attack_delta_ms = abs(atk_c - atk_r)

    yh_r, _ = librosa.effects.hpss(y_ref)
    yh_c, _ = librosa.effects.hpss(y_cand_eval)
    hpr_r = float(np.sum(yh_r ** 2) / (np.sum(y_ref ** 2) + 1e-12))
    hpr_c = float(np.sum(yh_c ** 2) / (np.sum(y_cand_eval ** 2) + 1e-12))
    hpr_delta = abs(hpr_c - hpr_r)

    # 6. Lag-tolerant unsorted RMS envelope correlation (with sorted fallback for legato stems)
    lag_corr = _lag_tolerant_env_corr(y_ref, y_cand_eval, sr=sr, max_lag_ms=150.0)
    s_env_r = np.sort(librosa.feature.rms(y=y_ref, frame_length=1024, hop_length=256)[0])
    s_env_c = np.sort(librosa.feature.rms(y=y_cand_eval, frame_length=1024, hop_length=256)[0])
    m_s = min(len(s_env_r), len(s_env_c))
    if m_s > 4 and np.std(s_env_r[:m_s]) > 1e-9 and np.std(s_env_c[:m_s]) > 1e-9:
        sorted_corr = float(np.corrcoef(s_env_r[:m_s], s_env_c[:m_s])[0, 1])
    else:
        sorted_corr = 0.0
    env_corr = float(np.clip(max(lag_corr, 0.7 * sorted_corr), 0.0, 1.0))

    # 7. Optional audio-native CLAP cosine similarity
    clap_sim = None
    if use_clap:
        try:
            import clap_scorer as cs
            clap_sim = cs.clap_audio_similarity(y_ref, y_cand_eval, sr=sr)
        except Exception:
            clap_sim = None

    # Composite timbre-aware local_score (0..100: 50 spectral balance + 50 timbre/articulation)
    score = 100.0
    score -= min(22.0, ltas_mae_db * 3.0)
    score -= min(16.0, mr_stft_l1 * 9.0)
    score -= min(8.0, abs(np.log2(max(centroid_ratio, 0.1))) * 10.0)
    score -= min(4.0, abs(tilt_delta) * 1.0)
    score -= min(20.0, mfcc_dist * 28.0)
    score -= min(10.0, attack_delta_ms / 4.5)
    score -= min(10.0, hpr_delta * 25.0)
    score -= min(10.0, max(0.0, 1.0 - env_corr) * 10.0)
    if clap_sim is not None and clap_sim > 0.5:
        score = min(100.0, score + (float(clap_sim) - 0.5) * 20.0)
    if clipping:
        score -= 20.0
    score = float(np.clip(score, 0.0, 100.0))

    # Companion audible_score: identical formula with Mel-weighted active STFT L1
    aud_score = 100.0
    aud_score -= min(22.0, ltas_mae_db * 3.0)
    aud_score -= min(16.0, mel_stft_l1 * 9.0)
    aud_score -= min(8.0, abs(np.log2(max(centroid_ratio, 0.1))) * 10.0)
    aud_score -= min(4.0, abs(tilt_delta) * 1.0)
    aud_score -= min(20.0, mfcc_dist * 28.0)
    aud_score -= min(10.0, attack_delta_ms / 4.5)
    aud_score -= min(10.0, hpr_delta * 25.0)
    aud_score -= min(10.0, max(0.0, 1.0 - env_corr) * 10.0)
    if clap_sim is not None and clap_sim > 0.5:
        aud_score = min(100.0, aud_score + (float(clap_sim) - 0.5) * 20.0)
    if clipping:
        aud_score -= 20.0
    aud_score = float(np.clip(aud_score, 0.0, 100.0))

    return {
        "local_score": round(score, 2),
        "audible_score": round(aud_score, 2),
        "ltas_mae_db": round(ltas_mae_db, 2),
        "band_delta_db": {str(int(b)): round(float(d), 2) for b, d in zip(bands, band_delta)},
        "band_weights": {str(int(b)): round(float(bw), 2) for b, bw in zip(bands, band_w)},
        "mr_stft_l1": round(mr_stft_l1, 3),
        "mel_stft_l1": round(mel_stft_l1, 3),
        "mr_stft_sc": round(mr_stft_sc, 3),
        "centroid_ref_hz": round(c_ref, 1),
        "centroid_cand_hz": round(c_cand, 1),
        "centroid_ratio": round(centroid_ratio, 3),
        "tilt_delta_db_per_oct": round(tilt_delta, 2),
        "mfcc_dist": round(mfcc_dist, 4),
        "attack_delta_ms": round(attack_delta_ms, 1),
        "atk_ref_ms": round(float(atk_r), 1),
        "atk_cand_ms": round(float(atk_c), 1),
        "hpr_delta": round(hpr_delta, 4),
        "env_corr": round(env_corr, 3),
        "clap_sim": clap_sim,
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


def _ltas_strip(y_ref, y_cand, w, sr=22050, h=48, seed_instrument=None):
    """Bottom diagnostic strip: active-band weighted octave-band LTAS delta bars."""
    strip = np.full((h, w, 3), 24, dtype=np.uint8)
    bands = tc.OCTAVE_BANDS_HZ
    _, _, delta, _, bw = _weighted_ltas_delta(y_ref, y_cand, sr, bands, seed_instrument=seed_instrument)
    mid_y = h // 2
    strip[mid_y, :, :] = 90
    bar_w = max(8, w // (len(bands) + 1))
    for i, (d, weight) in enumerate(zip(delta, bw)):
        if weight < 0.2:
            continue
        x0 = int((i + 0.5) * (w / len(bands))) - bar_w // 3
        x1 = min(w, x0 + (2 * bar_w) // 3)
        px = int(np.clip(abs(d) / 10.0, 0.0, 1.0) * (mid_y - 4))
        if d >= 0:
            strip[mid_y - px:mid_y, max(0, x0):x1] = [240, 140, 50]  # bright/excess
        else:
            strip[mid_y:mid_y + px, max(0, x0):x1] = [70, 170, 240]  # dark/deficit
    return strip


def render_diagnostic_png(ref_wav, cand_wav, out_png, *,
                          blind_b_wav=None, randomize_order=False, sr=22050,
                          aligned_phrase=True, apply_eval_reverb=True, seed_instrument=None):
    """Render a multi-panel Mel spectrogram + LTAS delta PNG for Qwen Vision."""
    y_ref = _load_active_slice(ref_wav, sr=sr, max_sec=4.5)
    if seed_instrument in ("flute", "violin"):
        y_ref = _eval_hpf(y_ref, sr, cutoff_hz=120.0)
    y_ref = _normalize_rms(y_ref)
    if aligned_phrase:
        y_a = _normalize_rms(_load_cand_aligned(cand_wav, len(y_ref), sr=sr))
    else:
        y_a = _normalize_rms(_load_active_slice(cand_wav, sr=sr, max_sec=4.5))
    if apply_eval_reverb:
        y_a = _apply_neutral_eval_reverb(y_a, y_ref, sr=sr)

    p_ref = _mel_panel(y_ref, sr=sr)

    if blind_b_wav is None:
        p_a = _mel_panel(y_a, sr=sr)
        w = min(p_ref.shape[1], p_a.shape[1])
        sep = np.full((6, w, 3), 235, dtype=np.uint8)
        strip = _ltas_strip(y_ref, y_a, w, sr=sr, h=48, seed_instrument=seed_instrument)
        combo = np.vstack([p_ref[:, :w], sep, p_a[:, :w], sep, strip])
        _write_png_rgb(combo, out_png)
        return {"png_path": os.path.abspath(out_png), "mode": "absolute", "mapping": None}

    if aligned_phrase:
        y_b = _normalize_rms(_load_cand_aligned(blind_b_wav, len(y_ref), sr=sr))
    else:
        y_b = _normalize_rms(_load_active_slice(blind_b_wav, sr=sr, max_sec=4.5))
    if apply_eval_reverb:
        y_b = _apply_neutral_eval_reverb(y_b, y_ref, sr=sr)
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
