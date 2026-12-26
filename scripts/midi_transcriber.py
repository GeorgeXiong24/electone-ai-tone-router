"""Lightweight offline Spotify Basic-Pitch ONNX polyphonic MIDI transcriber (deep_v11).

Runs Spotify's ICASSP-2022 `nmp.onnx` (230 KB) purely via `onnxruntime` + `numpy`/`scipy`
(zero TensorFlow dependency, ~60-120 ms per 5s audio slice on CPU).
Produces accurate `(start_s, duration_s, midi_note, velocity_0_1)` tuples with true
note offsets, rests, polyphonic chords, and RMS-calibrated dynamics.
"""
import os
import sys
import numpy as np
from scipy.signal import argrelmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402

ONNX_PATH = os.path.join(_cache_env.WORKSPACE, "models", "basic_pitch", "nmp.onnx")

AUDIO_SAMPLE_RATE = 22050
FFT_HOP = 256
AUDIO_WINDOW_LENGTH = 2
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP  # 86
ANNOT_N_FRAMES = ANNOTATIONS_FPS * AUDIO_WINDOW_LENGTH  # 172
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_WINDOW_LENGTH - FFT_HOP  # 43844
MIDI_OFFSET = 21
MAX_FREQ_IDX = 87
MAGIC_ALIGNMENT_OFFSET = 0.0018

_SESS = None
_INPUT_NAME = None
_OUT_IDX = None


def _get_session():
    global _SESS, _INPUT_NAME, _OUT_IDX
    if _SESS is not None:
        return _SESS, _INPUT_NAME, _OUT_IDX
    if not os.path.isfile(ONNX_PATH):
        return None, None, None
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # Identify outputs robustly by last dimension (264=contour, 88=note/onset)
    # In Spotify's nmp.onnx: StatefulPartitionedCall:0=(B,172,264) contour,
    # StatefulPartitionedCall:1=(B,172,88) note, StatefulPartitionedCall:2=(B,172,88) onset.
    outs = sess.get_outputs()
    idx_map = {}
    for i, o in enumerate(outs):
        if o.name.endswith(":0") or (len(o.shape) == 3 and o.shape[-1] == 264):
            idx_map["contour"] = i
        elif o.name.endswith(":1"):
            idx_map["note"] = i
        elif o.name.endswith(":2"):
            idx_map["onset"] = i
    if "note" not in idx_map or "onset" not in idx_map:
        # Fallback positional matching
        idx_map = {"contour": 0, "note": 1, "onset": 2}
    _SESS, _INPUT_NAME, _OUT_IDX = sess, in_name, idx_map
    return _SESS, _INPUT_NAME, _OUT_IDX


def _window_audio(y, n_overlapping_frames=30):
    """Window 22050 Hz mono waveform into overlapping 43844-sample frames (Spotify exact)."""
    overlap_len = n_overlapping_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len
    y = np.asarray(y, dtype=np.float32)
    # Peak-normalize gentle input so quiet stems still activate the neural detector cleanly
    pk = float(np.max(np.abs(y)))
    if pk > 1e-6:
        y = y / pk * 0.85
    y_pad = np.concatenate([np.zeros(overlap_len // 2, dtype=np.float32), y])
    windows = []
    for start in range(0, len(y_pad), hop_size):
        chunk = y_pad[start:start + AUDIO_N_SAMPLES]
        if len(chunk) < AUDIO_N_SAMPLES:
            chunk = np.pad(chunk, (0, AUDIO_N_SAMPLES - len(chunk)))
        windows.append(chunk)
        if start + AUDIO_N_SAMPLES >= len(y_pad):
            break
    return np.stack(windows, axis=0)[:, :, None].astype(np.float32)


def _unwrap_output(arr, audio_orig_len, n_overlapping_frames=30):
    """Stitch overlapping window predictions cleanly (Spotify exact)."""
    n_olap = int(0.5 * n_overlapping_frames)
    if n_olap > 0:
        arr = arr[:, n_olap:-n_olap, :]
    unwrapped = arr.reshape(-1, arr.shape[-1])
    n_expected = int(audio_orig_len * (ANNOT_N_FRAMES / float(AUDIO_N_SAMPLES)))
    return unwrapped[:max(1, n_expected), :]


def _infer_onsets(onsets, frames, n_diff=2):
    diffs = []
    for n in range(1, n_diff + 1):
        pad = np.concatenate([np.zeros((n, frames.shape[1]), dtype=frames.dtype), frames], axis=0)
        diffs.append(pad[n:, :] - pad[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0
    frame_diff[:n_diff, :] = 0
    fd_max = float(np.max(frame_diff))
    if fd_max > 1e-8:
        frame_diff = float(np.max(onsets)) * frame_diff / fd_max
    return np.maximum(onsets, frame_diff)


def _frames_to_time(n_frames):
    orig_t = np.arange(n_frames, dtype=np.float64) * (FFT_HOP / float(AUDIO_SAMPLE_RATE))
    win_nums = np.floor(np.arange(n_frames, dtype=np.float64) / float(ANNOT_N_FRAMES))
    win_off = (FFT_HOP / float(AUDIO_SAMPLE_RATE)) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / float(FFT_HOP))
    ) + MAGIC_ALIGNMENT_OFFSET
    return orig_t - (win_off * win_nums)


def _decode_notes_polyphonic(frames, onsets, *,
                             onset_thresh=0.45, frame_thresh=0.28,
                             min_note_frames=6, min_midi=21, max_midi=108,
                             energy_tol=10, melodia_trick=True):
    n_frames = frames.shape[0]
    onsets = onsets.copy()
    frames = frames.copy()

    lo_idx = max(0, int(min_midi) - MIDI_OFFSET)
    hi_idx = min(frames.shape[1], int(max_midi) - MIDI_OFFSET + 1)
    if lo_idx > 0:
        onsets[:, :lo_idx] = 0.0
        frames[:, :lo_idx] = 0.0
    if hi_idx < frames.shape[1]:
        onsets[:, hi_idx:] = 0.0
        frames[:, hi_idx:] = 0.0

    onsets = _infer_onsets(onsets, frames)

    peak_mat = np.zeros_like(onsets)
    peaks = argrelmax(onsets, axis=0)
    peak_mat[peaks] = onsets[peaks]

    onset_t, onset_f = np.where(peak_mat >= onset_thresh)
    onset_t = onset_t[::-1]
    onset_f = onset_f[::-1]

    rem = frames.copy()
    events = []
    for s_idx, f_idx in zip(onset_t, onset_f):
        if s_idx >= n_frames - 1:
            continue
        i = int(s_idx) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if rem[i, f_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1
        i -= k
        if i - int(s_idx) < min_note_frames:
            continue
        rem[s_idx:i, f_idx] = 0.0
        if f_idx < MAX_FREQ_IDX:
            rem[s_idx:i, f_idx + 1] = 0.0
        if f_idx > 0:
            rem[s_idx:i, f_idx - 1] = 0.0
        amp = float(np.mean(frames[s_idx:i, f_idx]))
        events.append((int(s_idx), int(i), int(f_idx) + MIDI_OFFSET, amp))

    if melodia_trick:
        while float(np.max(rem)) > frame_thresh:
            i_mid, f_idx = np.unravel_index(int(np.argmax(rem)), rem.shape)
            rem[i_mid, f_idx] = 0.0

            i = int(i_mid) + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                if rem[i, f_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0
                rem[i, f_idx] = 0.0
                if f_idx < MAX_FREQ_IDX:
                    rem[i, f_idx + 1] = 0.0
                if f_idx > 0:
                    rem[i, f_idx - 1] = 0.0
                i += 1
            i_end = i - 1 - k

            i = int(i_mid) - 1
            k = 0
            while i > 0 and k < energy_tol:
                if rem[i, f_idx] < frame_thresh:
                    k += 1
                else:
                    k = 0
                rem[i, f_idx] = 0.0
                if f_idx < MAX_FREQ_IDX:
                    rem[i, f_idx + 1] = 0.0
                if f_idx > 0:
                    rem[i, f_idx - 1] = 0.0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start < min_note_frames:
                continue
            amp = float(np.mean(frames[i_start:i_end, f_idx]))
            events.append((int(i_start), int(i_end), int(f_idx) + MIDI_OFFSET, amp))

    return events


def transcribe_audio_basic_pitch(y_22k, *, min_midi=28, max_midi=96,
                                 monophonic=False, max_notes=72,
                                 onset_thresh=0.50, frame_thresh=0.30):
    """Transcribe a 22050 Hz mono waveform slice into `[(start_s, dur_s, midi, vel_0_1), ...]`.

    Uses Spotify's official ICASSP-2022 defaults (`onset_thresh=0.50`, `frame_thresh=0.30`,
    `min_note_frames=11`) plus same-pitch micro-gap merging to prevent double-triggered attacks.
    Returns `None` if basic-pitch ONNX is unavailable, or a sorted list of note tuples.
    """
    sess, in_name, out_idx = _get_session()
    if sess is None:
        return None
    y = np.asarray(y_22k, dtype=np.float32)
    if len(y) < 4096:
        return []

    win_batch = _window_audio(y, n_overlapping_frames=30)
    raw_outs = sess.run(None, {in_name: win_batch})
    note_mat = _unwrap_output(raw_outs[out_idx["note"]], len(y), n_overlapping_frames=30)
    onset_mat = _unwrap_output(raw_outs[out_idx["onset"]], len(y), n_overlapping_frames=30)

    raw_ev = _decode_notes_polyphonic(
        note_mat, onset_mat,
        onset_thresh=onset_thresh, frame_thresh=frame_thresh,
        min_note_frames=11, min_midi=min_midi, max_midi=max_midi,
    )
    if len(raw_ev) < 3:
        raw_ev = _decode_notes_polyphonic(
            note_mat, onset_mat,
            onset_thresh=max(0.32, onset_thresh - 0.15),
            frame_thresh=max(0.20, frame_thresh - 0.10),
            min_note_frames=8, min_midi=min_midi, max_midi=max_midi,
        )
    if not raw_ev:
        return []

    times_s = _frames_to_time(note_mat.shape[0] + 1)
    max_t = float(len(y)) / float(AUDIO_SAMPLE_RATE)
    g_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12

    # Compute true local RMS per note for expressive velocity matching
    scored = []
    for s_f, e_f, midi, amp in raw_ev:
        t0 = float(np.clip(times_s[min(s_f, len(times_s) - 1)], 0.0, max_t))
        t1 = float(np.clip(times_s[min(e_f, len(times_s) - 1)], t0 + 0.10, max_t))
        dur = float(np.clip(t1 - t0, 0.11, 2.8))
        i0 = int(round(t0 * AUDIO_SAMPLE_RATE))
        i1 = min(len(y), max(i0 + 256, int(round((t0 + min(dur, 0.35)) * AUDIO_SAMPLE_RATE))))
        seg_rms = float(np.sqrt(np.mean(y[i0:i1] ** 2))) + 1e-12
        rel_rms = seg_rms / g_rms
        if rel_rms < 0.12:
            continue
        vel = float(np.clip(0.38 + 0.40 * min(rel_rms, 1.4) + 0.18 * amp, 0.38, 0.95))
        scored.append((t0, dur, int(np.clip(midi, min_midi, max_midi)), vel, float(amp) * rel_rms))

    if not scored:
        return []

    # Merge micro-split same-pitch fragments (< 95ms gap) so sustained notes never double-attack
    by_pitch = {}
    for ev in sorted(scored, key=lambda x: x[0]):
        m = ev[2]
        lst = by_pitch.setdefault(m, [])
        if lst:
            pt0, pdur, pm, pvel, pimp = lst[-1]
            if ev[0] <= pt0 + pdur + 0.095:
                new_end = max(pt0 + pdur, ev[0] + ev[1])
                lst[-1] = (pt0, min(2.8, new_end - pt0), pm, max(pvel, ev[3]), max(pimp, ev[4]))
                continue
        lst.append(ev)
    scored = [ev for lst in by_pitch.values() for ev in lst]
    scored.sort(key=lambda x: (x[0], -x[4]))

    # For monophonic stems, keep strongest voice & suppress octave-up harmonics
    if monophonic and len(scored) > 1:
        kept = []
        for ev in scored:
            t0, dur, midi, vel, imp = ev
            if kept:
                pt0, pdur, pmidi, pvel, pimp = kept[-1]
                if t0 < pt0 + pdur - 0.03:
                    if abs(t0 - pt0) <= 0.06:
                        # Prefer lower fundamental if within 12/19 semitones and comparable strength
                        if (midi - pmidi) in (12, 19) and pimp >= 0.45 * imp:
                            continue
                        if (pmidi - midi) in (12, 19) and imp >= 0.45 * pimp:
                            kept[-1] = ev
                            continue
                        if imp > pimp:
                            kept[-1] = ev
                        continue
                    else:
                        new_pdur = max(0.08, t0 - pt0)
                        kept[-1] = (pt0, new_pdur, pmidi, pvel, pimp)
            kept.append(ev)
        scored = kept

    if len(scored) > max_notes:
        scored.sort(key=lambda x: x[4], reverse=True)
        scored = scored[:max_notes]
        scored.sort(key=lambda x: x[0])

    return [(round(t0, 4), round(dur, 4), int(m), round(vel, 3)) for (t0, dur, m, vel, _imp) in scored]
