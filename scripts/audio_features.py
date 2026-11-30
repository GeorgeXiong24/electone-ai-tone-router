"""84-dim acoustic feature extractor for Student Model (Phase 1.2)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402


def _active_slice(y, sr, max_sec=4.5):
    win = int(round(max_sec * sr))
    if len(y) <= win:
        return y
    hop = max(1, int(0.5 * sr))
    best_i, best_e = 0, -1.0
    for i in range(0, len(y) - win + 1, hop):
        e = float(np.mean(y[i:i + win] ** 2))
        if e > best_e:
            best_e = e
            best_i = i
    return y[best_i:best_i + win]


def extract_features(wav_path_or_array, sr=22050):
    """Extract an 84-dim float32 acoustic feature vector from an audio file or mono array."""
    import librosa

    if isinstance(wav_path_or_array, str):
        y, _ = librosa.load(wav_path_or_array, sr=sr, mono=True)
    else:
        y = np.asarray(wav_path_or_array, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=1)

    if len(y) < 1024:
        y = np.pad(y, (0, 1024 - len(y)))
    y = _active_slice(y.astype(np.float64), sr, max_sec=4.5)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    y = y * (0.1 / rms)

    n_fft = 2048
    hop = 512

    # 1. 20 MFCC means + 20 MFCC stds (40)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)

    # 2. 8 Octave-band LTAS means (mean-centered dB) + 8 temporal stds (16)
    S_pow = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bands = tc.OCTAVE_BANDS_HZ
    oct_means, oct_stds = [], []
    for fc in bands:
        lo, hi = fc / np.sqrt(2.0), fc * np.sqrt(2.0)
        sel = (freqs >= lo) & (freqs < hi)
        if np.any(sel):
            band_pow = np.mean(S_pow[sel, :], axis=0) + 1e-18
            band_db = 10.0 * np.log10(band_pow)
            oct_means.append(float(np.mean(band_db)))
            oct_stds.append(float(np.std(band_db)))
        else:
            oct_means.append(-100.0)
            oct_stds.append(0.0)
    oct_means = np.array(oct_means, dtype=np.float64)
    oct_means_centered = oct_means - np.mean(oct_means)
    oct_stds = np.array(oct_stds, dtype=np.float64)

    # 3. Spectral shape stats (11)
    cent = librosa.feature.spectral_centroid(S=np.sqrt(S_pow), sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=np.sqrt(S_pow), sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(S=np.sqrt(S_pow), sr=sr, roll_percent=0.85)[0]
    flat = librosa.feature.spectral_flatness(S=np.sqrt(S_pow))[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]

    x_oct = np.log2(np.asarray(bands, dtype=np.float64))
    x_oct -= x_oct.mean()
    tilt = float(np.sum(x_oct * oct_means_centered) / (np.sum(x_oct ** 2) + 1e-12))

    spec_stats = np.array([
        np.mean(cent) / 1000.0, np.std(cent) / 1000.0,
        np.mean(bw) / 1000.0, np.std(bw) / 1000.0,
        np.mean(roll) / 1000.0, np.std(roll) / 1000.0,
        np.mean(flat), np.std(flat),
        np.mean(zcr), np.std(zcr),
        tilt,
    ], dtype=np.float64)

    # 4. HPSS, onset, attack/sustain, voiced/pitch, dynamic range (9)
    y_h, _y_p = librosa.effects.hpss(y)
    harm_ratio = float(np.sum(y_h ** 2) / (np.sum(y ** 2) + 1e-12))
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    rms_frames = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    n_f = len(rms_frames)
    att_rms = float(np.mean(rms_frames[:max(1, n_f // 6)])) + 1e-9
    sus_rms = float(np.mean(rms_frames[max(1, n_f // 6):])) + 1e-9
    att_sus_ratio = float(np.clip(att_rms / sus_rms, 0.0, 10.0))

    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C1"), fmax=librosa.note_to_hz("C7"),
        sr=sr, frame_length=2048, hop_length=hop,
    )
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0
    valid_f0 = f0[voiced_flag] if (f0 is not None and voiced_flag is not None and np.any(voiced_flag)) else np.array([])
    if len(valid_f0) > 0:
        midis = librosa.hz_to_midi(valid_f0)
        midi_med = float(np.median(midis)) / 100.0
        midi_iqr = float(np.percentile(midis, 75) - np.percentile(midis, 25)) / 24.0
    else:
        midi_med = 0.60
        midi_iqr = 0.0

    rms_db = 20.0 * np.log10(rms_frames + 1e-12)
    dyn_range_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)) / 40.0

    dyn_stats = np.array([
        harm_ratio,
        float(np.mean(onset_env)), float(np.std(onset_env)), float(np.max(onset_env)),
        att_sus_ratio,
        voiced_ratio,
        midi_med, midi_iqr,
        dyn_range_db,
    ], dtype=np.float64)

    # 5. 8-band Mel 90th-vs-10th percentile contrast (8)
    mel = librosa.feature.melspectrogram(S=S_pow, sr=sr, n_mels=8, fmin=40.0, fmax=10000.0)
    mel_db = 10.0 * np.log10(mel + 1e-12)
    mel_contrast = (np.percentile(mel_db, 90, axis=1) - np.percentile(mel_db, 10, axis=1)) / 40.0

    vec = np.concatenate([
        mfcc_mean, mfcc_std, oct_means_centered, oct_stds,
        spec_stats, dyn_stats, mel_contrast,
    ]).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    assert vec.shape == (84,), f"Expected (84,), got {vec.shape}"
    return vec


if __name__ == "__main__":
    v = extract_features(r"workspace\stems\韦礼安 - 女孩\guitar.flac")
    print("Feature shape:", v.shape, "min:", float(v.min()), "max:", float(v.max()), "nan:", int(np.isnan(v).sum()))
