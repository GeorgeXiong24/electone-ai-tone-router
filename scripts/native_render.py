"""1:1 native SFZ renderer using sfizz_render.exe (with SFZ-opcode DSP fallback).

All temporary MIDI files and caches stay inside the project workspace.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402

ROOT = _cache_env.ROOT
SFIZZ_CANDIDATES = [
    os.path.join(ROOT, "tools", "sfizz", "bin", "Release", "sfizz_render.exe"),
    os.path.join(ROOT, "tools", "sfizz", "sfizz_render.exe"),
]


def find_sfizz_cli():
    """Return path to sfizz_render.exe if installed under tools/sfizz/."""
    for p in SFIZZ_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def _varlen(val):
    val = int(max(0, val))
    buf = [val & 0x7F]
    val >>= 7
    while val:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(buf))


def write_midi(events, path, bpm=120.0, channel=0):
    """Write a Standard MIDI File (Format 0) from [(start_s, dur_s, midi, vel)].

    Velocity `vel` in (0.0, 1.0] is scaled to 1..127; values > 1.0 are clamped to 1..127.
    """
    tpq = 480
    us_per_beat = int(round(60_000_000.0 / bpm))
    ticks_per_sec = tpq * (bpm / 60.0)

    msgs = []
    for start_s, dur_s, midi, vel in events:
        v_f = float(vel)
        v_i = int(round(v_f * 127.0)) if v_f <= 1.0 else int(round(v_f))
        v_i = max(1, min(127, v_i))
        note = max(0, min(127, int(midi)))
        t_on = int(round(max(0.0, float(start_s)) * ticks_per_sec))
        t_off = int(round(max(float(start_s) + 0.02, float(start_s) + float(dur_s)) * ticks_per_sec))
        msgs.append((t_on, 1, bytes([0x90 | (channel & 0x0F), note, v_i])))
        msgs.append((t_off, 0, bytes([0x80 | (channel & 0x0F), note, 0])))

    msgs.sort(key=lambda x: (x[0], x[1]))
    track = bytearray()
    # Tempo meta event at tick 0
    track += _varlen(0) + b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")
    last_tick = 0
    for tick, _order, data in msgs:
        delta = max(0, tick - last_tick)
        track += _varlen(delta) + data
        last_tick = tick
    # End of track with +1 beat tail so sfizz_render lets release ring
    track += _varlen(tpq) + b"\xFF\x2F\x00"

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    trk_chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + trk_chunk)
    return path


def _parse_sfz(sfz_path):
    """Minimal SFZ parser for <global> opcodes and <region> sample mappings."""
    with open(sfz_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    # Strip // comments
    text = re.sub(r"//.*", "", text)
    glob = {}
    regions = []
    mode = None
    tokens = text.split()
    cur = {}
    for tok in tokens:
        if tok == "<global>":
            mode = "global"
            continue
        if tok == "<group>":
            mode = "group"
            continue
        if tok == "<region>":
            if mode == "region" and cur:
                regions.append(cur)
            mode = "region"
            cur = {}
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            if mode == "global":
                glob[k] = v
            elif mode == "region":
                cur[k] = v
    if mode == "region" and cur:
        regions.append(cur)
    return glob, regions


def _biquad_lpf(y, sr, cutoff_hz, q=0.707):
    from scipy.signal import sosfilt, butter
    nyq = 0.5 * sr
    fc = float(np.clip(cutoff_hz, 30.0, nyq * 0.95))
    sos = butter(2, fc / nyq, btype="low", output="sos")
    return sosfilt(sos, y)


def _peaking_eq(y, sr, freq_hz, gain_db, q=1.0):
    from scipy.signal import lfilter
    if abs(gain_db) < 0.05:
        return y
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(freq_hz, 0.45 * sr) / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return lfilter(b, a, y)


def _render_sfz_dsp_fallback(sfz_path, events, out_wav, sr=44100):
    """Render an SFZ using its <global> opcodes + <region> WAVs in scipy."""
    import soundfile as sf
    glob, regions = _parse_sfz(sfz_path)
    sfz_dir = os.path.dirname(os.path.abspath(sfz_path))

    cutoff = float(glob.get("cutoff", 16000.0))
    fil_veltrack = float(glob.get("fil_veltrack", 0.0))
    amp_veltrack = float(glob.get("amp_veltrack", 45.0))
    attack_s = max(0.001, float(glob.get("ampeg_attack", 0.003)))
    release_s = max(0.02, float(glob.get("ampeg_release", 0.35)))
    eq1 = float(glob.get("eq1_gain", 0.0))
    eq2 = float(glob.get("eq2_gain", 0.0))
    eq3 = float(glob.get("eq3_gain", 0.0))

    total_s = max(e[0] + e[1] for e in events) + release_s + 0.5
    buf = np.zeros(int(round(total_s * sr)), dtype=np.float64)
    sample_cache = {}

    def find_region(midi):
        for r in regions:
            lo = int(r.get("lokey", r.get("pitch_keycenter", 0)))
            hi = int(r.get("hikey", r.get("pitch_keycenter", 127)))
            if lo <= midi <= hi:
                return r
        return regions[0] if regions else None

    for start_s, dur_s, midi, vel in events:
        reg = find_region(int(midi))
        if not reg or "sample" not in reg:
            continue
        rel_samp = reg["sample"].replace("\\", os.sep)
        samp_path = rel_samp if os.path.isabs(rel_samp) else os.path.join(sfz_dir, rel_samp)
        if not os.path.isfile(samp_path):
            continue
        if samp_path not in sample_cache:
            w, w_sr = sf.read(samp_path, dtype="float64", always_2d=False)
            if w.ndim > 1:
                w = w.mean(axis=1)
            if w_sr != sr:
                import librosa
                w = librosa.resample(w, orig_sr=w_sr, target_sr=sr)
            sample_cache[samp_path] = w
        y = sample_cache[samp_path].copy()

        v_norm = float(vel) if float(vel) <= 1.0 else float(vel) / 127.0
        v_norm = float(np.clip(v_norm, 0.01, 1.0))

        # Pitch shift if region pitch_keycenter != midi
        center = int(reg.get("pitch_keycenter", midi))
        if center != int(midi):
            ratio = 2.0 ** ((int(midi) - center) / 12.0)
            n_out = max(16, int(round(len(y) / ratio)))
            x_old = np.linspace(0.0, 1.0, len(y))
            y = np.interp(np.linspace(0.0, 1.0, n_out), x_old, y)

        need = int(round((dur_s + release_s) * sr))
        if len(y) < need:
            y = np.pad(y, (0, need - len(y)))
        else:
            y = y[:need]

        # Attack + Release envelope
        n_att = min(len(y), max(1, int(round(attack_s * sr))))
        y[:n_att] *= np.linspace(0.0, 1.0, n_att)
        i_rel0 = min(len(y), int(round(dur_s * sr)))
        n_rel = len(y) - i_rel0
        if n_rel > 1:
            y[i_rel0:] *= np.linspace(1.0, 0.0, n_rel)

        # Velocity-tracked LPF + 3-band EQ
        note_cutoff = cutoff * (2.0 ** ((fil_veltrack / 1200.0) * (v_norm - 0.5)))
        y = _biquad_lpf(y, sr, note_cutoff)
        y = _peaking_eq(y, sr, 120.0, eq1)
        y = _peaking_eq(y, sr, 800.0, eq2)
        y = _peaking_eq(y, sr, 4000.0, eq3)

        amp = (1.0 - (amp_veltrack / 100.0) * (1.0 - v_norm))
        i0 = int(round(start_s * sr))
        i1 = min(len(buf), i0 + len(y))
        buf[i0:i1] += y[:i1 - i0] * amp

    peak = float(np.abs(buf).max())
    if peak > 0.95:
        buf = buf * (0.90 / peak)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    sf.write(out_wav, buf.astype(np.float32), sr, subtype="PCM_16")
    return "sfz_dsp_fallback"


def render_sfz(sfz_path, events, out_wav, sr=44100):
    """Render MIDI events through an SFZ file using sfizz_render.exe (or DSP fallback)."""
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    cli = find_sfizz_cli()
    renderer = None

    if cli:
        tmp_dir = os.path.join(_cache_env.CACHE_ROOT, "tmp_midi")
        os.makedirs(tmp_dir, exist_ok=True)
        fd, mid_path = tempfile.mkstemp(suffix=".mid", dir=tmp_dir)
        os.close(fd)
        try:
            write_midi(events, mid_path)
            cmd = [
                cli,
                "--sfz", os.path.abspath(sfz_path),
                "--midi", mid_path,
                "--wav", os.path.abspath(out_wav),
                "--samplerate", str(int(sr)),
                "--use-eot",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and os.path.isfile(out_wav):
                y_chk, _ = sf.read(out_wav, dtype="float32", always_2d=False)
                if y_chk.size > 0 and float(np.abs(y_chk).max()) > 1e-5:
                    renderer = "sfizz_cli"
        except Exception:
            renderer = None
        finally:
            if os.path.isfile(mid_path):
                os.unlink(mid_path)

    if renderer is None:
        renderer = _render_sfz_dsp_fallback(sfz_path, events, out_wav, sr=sr)

    y, y_sr = sf.read(out_wav, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y_mono = y.mean(axis=1)
    else:
        y_mono = y
    peak = float(np.abs(y_mono).max()) + 1e-12
    rms = float(np.sqrt(np.mean(y_mono ** 2))) + 1e-12
    return {
        "wav_path": os.path.abspath(out_wav),
        "renderer": renderer,
        "peak_dbfs": round(20.0 * float(np.log10(peak)), 2),
        "rms_dbfs": round(20.0 * float(np.log10(rms)), 2),
        "duration_s": round(len(y_mono) / float(y_sr), 3),
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Render an SFZ file using sfizz_render.exe.")
    ap.add_argument("--sfz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phrase", choices=["upper", "lower", "pedal"], default="lower")
    args = ap.parse_args()

    import build_song_tone as bst
    ev = {"upper": bst.upper_phrase, "lower": bst.lower_phrase, "pedal": bst.pedal_phrase}[args.phrase]()
    info = render_sfz(args.sfz, ev, args.out)
    print(json.dumps(info, indent=2))
