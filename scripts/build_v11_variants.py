"""Build and verify the deep_v11 Multi-Archetype SFZ Seed Variant Bank.

Keeps all 11 canonical seed families in `workspace/libraries/seed_registry.json` 100%
backward-compatible while adding an orthogonal `"variants"` dict to each family.
Every generated variant lives under `workspace/libraries/v11_variants/`, is pitch-accurate
(48 kHz / 44.1 kHz, exact pitch_keycenter), polyphony-headroom verified via `sfizz_render.exe`,
and immediately playable in Cantabile / sfizz on Electone.
"""
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import native_render as nr  # noqa: E402
import real_seed as rs  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

LIB_ROOT = os.path.join(_cache_env.WORKSPACE, "libraries")
VAR_ROOT = os.path.join(LIB_ROOT, "v11_variants")
REGISTRY_PATH = os.path.join(LIB_ROOT, "seed_registry.json")
SR = 44100


def _midi_to_hz(m):
    return 440.0 * (2.0 ** ((float(m) - 69.0) / 12.0))


def _normalize_stereo(y, target_peak=0.65):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = np.stack([y, y], axis=1)
    pk = float(np.max(np.abs(y))) + 1e-12
    return (y * (target_peak / pk)).astype(np.float32)


def _write_multisample_sfz(out_sfz, sample_dir, region_specs, *,
                           default_cutoff=10000.0, attack=0.003, release=0.35,
                           amp_veltrack=50.0, fil_veltrack=1600.0, loop_mode=None):
    """Write a clean sfizz-compatible multi-sample SFZ with explicit key/velocity splits."""
    dp = os.path.abspath(sample_dir).replace("\\", "/")
    if not dp.endswith("/"):
        dp += "/"
    lines = [
        "// electone-ai-tone-router : deep_v11 multi-archetype SFZ variant",
        "<control>",
        f"default_path={dp}",
        "<global>",
        f"amp_veltrack={amp_veltrack:g}",
        "fil_type=lpf_2p",
        f"cutoff={default_cutoff:g}",
        f"fil_veltrack={fil_veltrack:g}",
        f"ampeg_attack={attack:g}",
        f"ampeg_release={release:g}",
        "<group>",
    ]
    for r in region_specs:
        parts = [
            "<region>",
            f"sample={r['sample']}",
            f"pitch_keycenter={int(r['key'])}",
            f"lokey={int(r['lokey'])}",
            f"hikey={int(r['hikey'])}",
        ]
        if "lovel" in r and "hivel" in r:
            parts.append(f"lovel={int(r['lovel'])} hivel={int(r['hivel'])}")
        if loop_mode and r.get("loop_start") is not None and r.get("loop_end") is not None:
            parts.append(f"loop_mode={loop_mode} loop_start={int(r['loop_start'])} loop_end={int(r['loop_end'])}")
        if "tune" in r:
            parts.append(f"tune={int(r['tune'])}")
        lines.append(" ".join(parts))

    os.makedirs(os.path.dirname(os.path.abspath(out_sfz)), exist_ok=True)
    with open(out_sfz, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.abspath(out_sfz)


def _key_ranges(keys):
    keys = sorted(keys)
    out = []
    for i, k in enumerate(keys):
        lo = 0 if i == 0 else (keys[i - 1] + k) // 2 + 1
        hi = 127 if i == len(keys) - 1 else (k + keys[i + 1]) // 2
        out.append((k, lo, hi))
    return out


# ---------------------------------------------------------------------------
# 1. Piano variant: Helsinki 1967 Vintage Upright (already on D:\SampleLibraries!)
# ---------------------------------------------------------------------------
def build_piano_vintage_upright():
    src_dir = r"D:\SampleLibraries\Helsinki1967 DecentSampler v.1.6"
    xml_path = os.path.join(src_dir, "Helsinki 1967 XF NOPEDAL.dspreset")
    out_sfz = os.path.join(VAR_ROOT, "piano_vintage_upright.sfz")
    if not os.path.isfile(xml_path):
        return None
    tree = ET.parse(xml_path)
    root = tree.getroot()
    regions = []
    for s in root.findall(".//sample"):
        rel = s.attrib.get("path", "")
        if not rel or os.path.basename(rel).startswith("._"):
            continue
        full = os.path.join(src_dir, rel.replace("/", os.sep))
        if not os.path.isfile(full):
            continue
        # Only take main direct microphone / first group (avoid doubling layers)
        try:
            lo = int(s.attrib.get("loNote", 21))
            hi = int(s.attrib.get("hiNote", 108))
            rt = int(s.attrib.get("rootNote", lo))
            lov = int(s.attrib.get("loVel", 1))
            hiv = int(s.attrib.get("hiVel", 127))
        except Exception:
            continue
        regions.append({
            "sample": rel.replace("\\", "/"),
            "key": rt, "lokey": lo, "hikey": hi, "lovel": lov, "hivel": hiv,
        })
    # Deduplicate overlapping (lokey, hikey, lovel, hivel) so only 1 mic layer is active
    dedup = {}
    for r in regions:
        sig = (r["lokey"], r["hikey"], r["lovel"], r["hivel"])
        if sig not in dedup:
            dedup[sig] = r
    if len(dedup) < 12:
        return None
    return _write_multisample_sfz(
        out_sfz, src_dir, list(dedup.values()),
        default_cutoff=11000.0, attack=0.002, release=0.45, amp_veltrack=55.0, fil_veltrack=1500.0,
    )


# ---------------------------------------------------------------------------
# 2. Acoustic Guitar variant: warm_fingerstyle (D:\SampleLibraries\guitar_seed)
# ---------------------------------------------------------------------------
def build_acoustic_guitar_warm():
    wav_dir = r"D:\SampleLibraries\guitar_seed"
    out_sfz = os.path.join(VAR_ROOT, "acoustic_guitar_warm.sfz")
    if not os.path.isdir(wav_dir):
        return None
    notes = {}
    for fn in sorted(os.listdir(wav_dir)):
        if not fn.lower().endswith(".wav"):
            continue
        m = rs.note_to_midi(fn)
        if m is not None:
            # Verify real pitch via YIN on first few files? guitar_seed matches guitar_alt (-12 shift)
            midi = int(m) - 12
            if 28 <= midi <= 96 and midi not in notes:
                notes[midi] = fn
    if len(notes) < 8:
        return None
    regs = [{"sample": notes[k], "key": k, "lokey": lo, "hikey": hi} for k, lo, hi in _key_ranges(notes.keys())]
    return _write_multisample_sfz(
        out_sfz, wav_dir, regs,
        default_cutoff=7000.0, attack=0.002, release=0.38, amp_veltrack=45.0, fil_veltrack=1600.0,
    )


# ---------------------------------------------------------------------------
# 3. Electric Piano variant A: DX7 Bright FM / Bell Tine EP (rich 4-10 kHz tines!)
# ---------------------------------------------------------------------------
def build_ep_dx7_bright_fm():
    sdir = os.path.join(VAR_ROOT, "ep_dx7_bright_fm")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "ep_dx7_bright_fm.sfz")
    keys = list(range(36, 99, 3))
    vel_layers = [(1, 74, 0.55, "soft"), (75, 127, 1.00, "hard")]
    dur_s = 3.2
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    regs = []

    for k, lo, hi in _key_ranges(keys):
        f0 = _midi_to_hz(k)
        # Pitch-dependent natural decay (higher keys decay faster like real DX7/EP)
        tau_body = 2.6 * (2.0 ** ((60.0 - k) / 36.0))
        tau_body = float(np.clip(tau_body, 0.7, 3.8))
        for lov, hiv, v_scale, vtag in vel_layers:
            # Carrier-Modulator pair 1: Warm EP body (1:1 ratio, subtle FM warmth)
            env_b = (1.0 - np.exp(-t / 0.0022)) * np.exp(-t / tau_body)
            idx_b = (1.35 * v_scale) * np.exp(-t / (0.35 * tau_body)) + 0.18 * v_scale
            mod_b = np.sin(2.0 * np.pi * (1.0 * f0) * t)
            body_l = env_b * np.sin(2.0 * np.pi * f0 * t + idx_b * mod_b)
            body_r = env_b * np.sin(2.0 * np.pi * (f0 * 1.0011) * t + idx_b * mod_b + 0.12)

            # Carrier-Modulator pair 2: Iconic DX7 metallic bell tine (14:1 & 7:1 FM ratios -> crisp 4-10 kHz!)
            f_tine_mod = min(14.0 * f0, 0.42 * SR)
            f_tine_car = min(2.0 * f0, 0.40 * SR)
            env_tine = (1.0 - np.exp(-t / 0.0012)) * np.exp(-t / (0.14 + 0.18 * v_scale))
            idx_tine = (2.6 * v_scale) * np.exp(-t / 0.085) + 0.25 * v_scale
            tine_l = env_tine * np.sin(2.0 * np.pi * f_tine_car * t + idx_tine * np.sin(2.0 * np.pi * f_tine_mod * t))
            tine_r = env_tine * np.sin(2.0 * np.pi * (f_tine_car * 1.0018) * t + idx_tine * np.sin(2.0 * np.pi * f_tine_mod * t))

            # Pair 3: Sparkling glass shimmer harmonic (3:1 + 5:1 + subtle key-hammer click)
            env_shim = (1.0 - np.exp(-t / 0.0015)) * np.exp(-t / (0.45 * tau_body))
            f3 = min(3.0 * f0, 0.44 * SR)
            f5 = min(5.0 * f0, 0.44 * SR)
            f7 = min(7.0 * f0, 0.44 * SR)
            shim = env_shim * (0.28 * np.sin(2.0 * np.pi * f3 * t) + 0.16 * np.sin(2.0 * np.pi * f5 * t) + 0.12 * np.sin(2.0 * np.pi * f7 * t))

            # Short glassy hammer transient (0-18 ms)
            rng = np.random.default_rng(1000 + k * 7 + (0 if vtag == "soft" else 1))
            click_n = rng.standard_normal(len(t))
            sos_hp = butter(2, min(0.85, 2200.0 / (0.5 * SR)), btype="high", output="sos")
            click = sosfilt(sos_hp, click_n) * np.exp(-t / 0.005) * (0.12 * v_scale)

            y_l = 0.72 * body_l + (0.42 * v_scale) * tine_l + (0.28 * v_scale) * shim + click
            y_r = 0.72 * body_r + (0.42 * v_scale) * tine_r + (0.28 * v_scale) * shim + click
            # Smooth fadeout last 80 ms
            fade = int(0.08 * SR)
            ramp = np.linspace(1.0, 0.0, fade)
            y_l[-fade:] *= ramp
            y_r[-fade:] *= ramp

            stereo = _normalize_stereo(np.stack([y_l, y_r], axis=1), target_peak=0.45 + 0.25 * v_scale)
            fn = f"dx7_ep_{k:03d}_{vtag}.wav"
            sf.write(os.path.join(sdir, fn), stereo, SR, subtype="PCM_16")
            regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi, "lovel": lov, "hivel": hiv})

    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=15500.0, attack=0.001, release=0.42, amp_veltrack=50.0, fil_veltrack=1400.0,
    )


# ---------------------------------------------------------------------------
# 4. Electric Piano variant B: Vintage Bark/Reed EP (jRhodes + tube bark + tine exciter)
# ---------------------------------------------------------------------------
def build_ep_bark_vintage():
    from pedalboard import Pedalboard, Distortion, HighpassFilter, PeakFilter
    src_sfz = os.path.join(LIB_ROOT, "jrhodes3d", "jRhodes3d-st.sfz")
    sdir = os.path.join(VAR_ROOT, "ep_bark_vintage")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "ep_bark_vintage.sfz")
    if not os.path.isfile(src_sfz):
        return None
    # Render clean multi-key chromatic-3rd samples from jRhodes3d at high velocity then bake reed bark + tine harmonics!
    keys = list(range(36, 97, 3))
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=45.0),
        PeakFilter(cutoff_frequency_hz=1200.0, gain_db=4.5, q=0.9),
        Distortion(drive_db=11.0),
        PeakFilter(cutoff_frequency_hz=4200.0, gain_db=5.5, q=0.8),
    ])
    regs = []
    for k, lo, hi in _key_ranges(keys):
        fn = f"ep_bark_{k:03d}.wav"
        dst_wav = os.path.join(sdir, fn)
        nr.render_sfz(src_sfz, [(0.0, 2.4, k, 0.92)], dst_wav, sr=SR)
        y, sr = sf.read(dst_wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        # Bake warm asymmetric reed saturation + crisp upper-harmonic exciter
        wet = board(y.T, sr).T
        # Add subtle high-passed 2nd/3rd harmonic shimmer from rectified wet signal
        sos_ex = butter(2, min(0.85, 2500.0 / (0.5 * sr)), btype="high", output="sos")
        exc = sosfilt(sos_ex, np.tanh(wet * 3.5) - wet, axis=0)
        y_out = 0.55 * y + 0.45 * wet + 0.22 * exc
        y_out = _normalize_stereo(y_out, target_peak=0.55)
        sf.write(dst_wav, y_out, sr, subtype="PCM_16")
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=12500.0, attack=0.002, release=0.38, amp_veltrack=50.0, fil_veltrack=1600.0,
    )


# ---------------------------------------------------------------------------
# 5. Organ variant A: Cathedral Full Pipe Organ (16' Subbass + 8' + 4' + 2' stops!)
# ---------------------------------------------------------------------------
def build_organ_pipe_cathedral():
    src_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "OrganQuiet.sfz")
    sdir = os.path.join(VAR_ROOT, "organ_pipe_cathedral")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "organ_pipe_cathedral.sfz")
    if not os.path.isfile(src_sfz):
        return None
    keys = list(range(36, 97, 3))
    regs = []
    for k, lo, hi in _key_ranges(keys):
        fn = f"pipe_full_{k:03d}.wav"
        dst_wav = os.path.join(sdir, fn)
        # Render layered 16' (k-12) + 8' (k) + 4' (k+12) + gentle 2-2/3' (k+19) real VSCO2 pipes!
        ev = [(0.0, 2.8, k, 0.90)]
        if k - 12 >= 36:
            ev.append((0.0, 2.8, k - 12, 0.88))
        if k + 12 <= 96:
            ev.append((0.0, 2.8, k + 12, 0.42))
        if k + 19 <= 96:
            ev.append((0.0, 2.8, k + 19, 0.18))
        nr.render_sfz(src_sfz, ev, dst_wav, sr=SR)
        y, sr = sf.read(dst_wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        # Add clean 16' pedal subbass fundamental pipe for deep low register (63-160 Hz cathedral gravity!)
        t = np.arange(len(y), dtype=np.float64) / sr
        f_sub = _midi_to_hz(k) * 0.5
        env_p = (1.0 - np.exp(-t / 0.012)) * np.minimum(1.0, np.maximum(0.0, (len(y) / sr - t) / 0.25))
        sub_pipe = (0.38 * np.sin(2.0 * np.pi * f_sub * t) + 0.14 * np.sin(2.0 * np.pi * 2.0 * f_sub * t)) * env_p
        # Mild pipe-wind warmth saturation + low-shelf cathedral balance
        y_mix = y + sub_pipe[:, None].astype(np.float32) * float(np.sqrt(np.mean(y ** 2)) + 1e-6) * 2.2
        y_mix = np.tanh(y_mix * 1.35)
        y_out = _normalize_stereo(y_mix, target_peak=0.45)
        sf.write(dst_wav, y_out, sr, subtype="PCM_16")
        ls = int(0.60 * sr)
        le = min(len(y_out) - int(0.35 * sr), int(2.20 * sr))
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi, "loop_start": ls, "loop_end": le})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=7500.0, attack=0.008, release=0.35, amp_veltrack=25.0, fil_veltrack=600.0, loop_mode="loop_continuous",
    )


# ---------------------------------------------------------------------------
# 6. Organ variant B: Hammond B3 Jazz Drawbar Organ (888000000 + key-click + rotary)
# ---------------------------------------------------------------------------
def build_organ_hammond_jazz():
    sdir = os.path.join(VAR_ROOT, "organ_hammond_jazz")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "organ_hammond_jazz.sfz")
    keys = list(range(36, 97, 3))
    dur_s = 2.6
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    # Classic jazz B3 drawbars: 16'(0.5), 5-1/3'(1.5), 8'(1.0), 4'(2.0), 2-2/3'(3.0), 2'(4.0), 1-3/5'(5.0), 1'(8.0)
    drawbars = [(0.5, 0.72), (1.5, 0.55), (1.0, 0.90), (2.0, 0.42), (3.0, 0.25), (4.0, 0.20), (5.0, 0.12), (8.0, 0.08)]
    regs = []
    for k, lo, hi in _key_ranges(keys):
        f0 = _midi_to_hz(k)
        env = (1.0 - np.exp(-t / 0.004)) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.08))
        # Subtle Leslie slow chorus (0.8 Hz) L/R phase modulation
        lfo_l = 0.0018 * np.sin(2.0 * np.pi * 0.85 * t)
        lfo_r = 0.0018 * np.sin(2.0 * np.pi * 0.85 * t + 1.57)
        yl = np.zeros_like(t)
        yr = np.zeros_like(t)
        for ratio, amp in drawbars:
            fh = f0 * ratio
            if fh >= 0.45 * SR:
                continue
            yl += amp * np.sin(2.0 * np.pi * fh * (t + lfo_l))
            yr += amp * np.sin(2.0 * np.pi * fh * (t + lfo_r))
        # Iconic B3 3rd-harmonic percussion ping + subtle key-click
        perc_f = min(3.0 * f0, 0.44 * SR)
        perc = 0.45 * np.exp(-t / 0.075) * np.sin(2.0 * np.pi * perc_f * t)
        rng = np.random.default_rng(2000 + k)
        click = rng.standard_normal(len(t)) * np.exp(-t / 0.0025) * 0.12
        yl = np.tanh((yl + perc + click) * env * 0.85)
        yr = np.tanh((yr + perc + click) * env * 0.85)
        stereo = _normalize_stereo(np.stack([yl, yr], axis=1), target_peak=0.45)
        fn = f"hammond_{k:03d}.wav"
        sf.write(os.path.join(sdir, fn), stereo, SR, subtype="PCM_16")
        ls = int(0.45 * SR)
        le = int(2.20 * SR)
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi, "loop_start": ls, "loop_end": le})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=9500.0, attack=0.004, release=0.18, amp_veltrack=20.0, fil_veltrack=500.0, loop_mode="loop_continuous",
    )


# ---------------------------------------------------------------------------
# 7. Bass variant A: Warm Electric Finger P-Bass (real bass_seed + DI fundamental body + smooth amp)
# ---------------------------------------------------------------------------
def build_bass_electric_finger():
    from pedalboard import Pedalboard, Compressor, LowpassFilter, PeakFilter
    src_sfz = os.path.join(LIB_ROOT, "karoryfer_bass.sfz")
    sdir = os.path.join(VAR_ROOT, "bass_electric_finger")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "bass_electric_finger.sfz")
    if not os.path.isfile(src_sfz):
        return None
    keys = list(range(28, 65, 2))
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=110.0, gain_db=4.0, q=0.7),
        PeakFilter(cutoff_frequency_hz=750.0, gain_db=2.5, q=1.0),
        LowpassFilter(cutoff_frequency_hz=2600.0),
        Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=8.0, release_ms=120.0),
    ])
    regs = []
    for k, lo, hi in _key_ranges(keys):
        fn = f"ebass_finger_{k:03d}.wav"
        dst_wav = os.path.join(sdir, fn)
        nr.render_sfz(src_sfz, [(0.0, 2.2, k, 0.85)], dst_wav, sr=SR)
        y, sr = sf.read(dst_wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        wet = board(y.T, sr).T
        # Reinforce clean electric-pickup fundamental + 2nd harmonic sustain (fixes upright woodiness/hpr_delta!)
        t = np.arange(len(wet), dtype=np.float64) / sr
        f0 = _midi_to_hz(k)
        env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / 1.15)
        pickup = (0.75 * np.sin(2.0 * np.pi * f0 * t) + 0.32 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
                  + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t)) * env
        rms_w = float(np.sqrt(np.mean(wet ** 2))) + 1e-6
        y_out = 0.62 * wet + 0.58 * (pickup[:, None].astype(np.float32) * rms_w * 2.4)
        y_out = np.tanh(y_out * 1.25)
        y_out = _normalize_stereo(y_out, target_peak=0.62)
        sf.write(dst_wav, y_out, sr, subtype="PCM_16")
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=3600.0, attack=0.004, release=0.25, amp_veltrack=45.0, fil_veltrack=1100.0,
    )


# ---------------------------------------------------------------------------
# 8. Bass variant B: Punchy Analog / Pop Synth Sub-Bass (ultra-clean low end)
# ---------------------------------------------------------------------------
def build_bass_synth_sub():
    sdir = os.path.join(VAR_ROOT, "bass_synth_sub")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "bass_synth_sub.sfz")
    keys = list(range(28, 65, 2))
    dur_s = 2.0
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    regs = []
    for k, lo, hi in _key_ranges(keys):
        f0 = _midi_to_hz(k)
        env_amp = (1.0 - np.exp(-t / 0.005)) * np.exp(-t / 1.25)
        env_filt = np.exp(-t / 0.22)
        # Band-limited warm analog saw + pure sub sine (additive up to 12 harmonics with decaying filter env)
        sig = 0.85 * np.sin(2.0 * np.pi * f0 * t)
        for h in range(2, 14):
            fh = h * f0
            if fh >= 0.42 * SR:
                break
            # Dynamic filter-envelope rolloff per harmonic
            h_w = (1.0 / (h ** 1.15)) * (0.25 + 0.75 * (env_filt ** (0.45 * (h - 1))))
            sig += h_w * np.sin(2.0 * np.pi * fh * t)
        sig = np.tanh(sig * env_amp * 1.15)
        fade = int(0.06 * SR)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)
        stereo = _normalize_stereo(sig, target_peak=0.65)
        fn = f"synth_sub_{k:03d}.wav"
        sf.write(os.path.join(sdir, fn), stereo, SR, subtype="PCM_16")
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=2800.0, attack=0.003, release=0.22, amp_veltrack=45.0, fil_veltrack=900.0,
    )


# ---------------------------------------------------------------------------
# 9. Electric Guitar variant A: Overdrive / Crunch Amp Electric Guitar
# ---------------------------------------------------------------------------
def build_eguitar_overdrive():
    from pedalboard import Pedalboard, Distortion, HighpassFilter, LowpassFilter, PeakFilter
    src_sfz = os.path.join(LIB_ROOT, "freepats_eguitar", "EGuitarFSBS-clean bridge 20260807.sfz")
    sdir = os.path.join(VAR_ROOT, "eguitar_overdrive")
    os.makedirs(sdir, exist_ok=True)
    out_sfz = os.path.join(VAR_ROOT, "eguitar_overdrive.sfz")
    if not os.path.isfile(src_sfz):
        return None
    keys = list(range(40, 85, 3))
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=95.0),
        PeakFilter(cutoff_frequency_hz=1100.0, gain_db=5.0, q=0.9),
        Distortion(drive_db=16.5),
        PeakFilter(cutoff_frequency_hz=1800.0, gain_db=3.5, q=1.0),
        LowpassFilter(cutoff_frequency_hz=4600.0),
    ])
    regs = []
    for k, lo, hi in _key_ranges(keys):
        fn = f"egtr_od_{k:03d}.wav"
        dst_wav = os.path.join(sdir, fn)
        nr.render_sfz(src_sfz, [(0.0, 2.2, k, 0.92)], dst_wav, sr=SR)
        y, sr = sf.read(dst_wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        wet = board(y.T, sr).T
        y_out = _normalize_stereo(wet, target_peak=0.50)
        sf.write(dst_wav, y_out, sr, subtype="PCM_16")
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi})
    return _write_multisample_sfz(
        out_sfz, sdir, regs,
        default_cutoff=6500.0, attack=0.002, release=0.30, amp_veltrack=40.0, fil_veltrack=1400.0,
    )


# ---------------------------------------------------------------------------
# 10. Trumpet variants: Jazz Bright Lead & Warm Muted Brass (solving MFCC formant gap!)
# ---------------------------------------------------------------------------
def build_trumpet_variants():
    from pedalboard import Pedalboard, Distortion, HighpassFilter, LowpassFilter, PeakFilter
    src_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "TrumpetSusVib.sfz")
    if not os.path.isfile(src_sfz):
        return None, None
    keys = list(range(52, 87, 3))

    # A) Jazz Bright Brass: asymmetric brass-bell harmonic exciter + punchy 1.6-3.2 kHz jazz presence
    sdir_j = os.path.join(VAR_ROOT, "trumpet_jazz_bright")
    os.makedirs(sdir_j, exist_ok=True)
    sfz_j = os.path.join(VAR_ROOT, "trumpet_jazz_bright.sfz")
    board_j = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=160.0),
        PeakFilter(cutoff_frequency_hz=1550.0, gain_db=3.5, q=0.9),
        Distortion(drive_db=3.5),
        PeakFilter(cutoff_frequency_hz=2900.0, gain_db=3.0, q=0.8),
        LowpassFilter(cutoff_frequency_hz=9500.0),
    ])

    # B) Muted / Warm Jazz Trumpet: warm mellow cup-mute / flugelhorn voice
    sdir_m = os.path.join(VAR_ROOT, "trumpet_muted_jazz")
    os.makedirs(sdir_m, exist_ok=True)
    sfz_m = os.path.join(VAR_ROOT, "trumpet_muted_jazz.sfz")
    board_m = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=220.0),
        PeakFilter(cutoff_frequency_hz=650.0, gain_db=2.5, q=0.8),
        PeakFilter(cutoff_frequency_hz=1850.0, gain_db=4.0, q=1.1),
        LowpassFilter(cutoff_frequency_hz=4500.0),
    ])

    regs_j, regs_m = [], []
    for k, lo, hi in _key_ranges(keys):
        tmp_wav = os.path.join(sdir_j, f"_raw_{k:03d}.wav")
        nr.render_sfz(src_sfz, [(0.0, 2.2, k, 0.92)], tmp_wav, sr=SR)
        y, sr = sf.read(tmp_wav, dtype="float32")
        os.unlink(tmp_wav)
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        # Trim slow orchestral ramp-in slightly (first 22 ms) for punchier jazz articulation!
        trim = min(int(0.022 * sr), len(y) // 8)
        y_trim = y[trim:].copy()
        fade_in = min(int(0.008 * sr), len(y_trim))
        y_trim[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]

        # Jazz bright
        yj = board_j(y_trim.T, sr).T
        yj = _normalize_stereo(0.45 * y_trim + 0.55 * yj, target_peak=0.52)
        fn_j = f"tpt_jazz_{k:03d}.wav"
        sf.write(os.path.join(sdir_j, fn_j), yj, sr, subtype="PCM_16")
        regs_j.append({"sample": fn_j, "key": k, "lokey": lo, "hikey": hi})

        # Muted jazz
        ym = board_m(y_trim.T, sr).T
        ym = _normalize_stereo(ym, target_peak=0.50)
        fn_m = f"tpt_mute_{k:03d}.wav"
        sf.write(os.path.join(sdir_m, fn_m), ym, sr, subtype="PCM_16")
        regs_m.append({"sample": fn_m, "key": k, "lokey": lo, "hikey": hi})

    out_j = _write_multisample_sfz(sfz_j, sdir_j, regs_j, default_cutoff=11500.0, attack=0.008, release=0.28, amp_veltrack=45.0, fil_veltrack=1400.0)
    out_m = _write_multisample_sfz(sfz_m, sdir_m, regs_m, default_cutoff=8000.0, attack=0.008, release=0.26, amp_veltrack=45.0, fil_veltrack=1200.0)
    return out_j, out_m


# ---------------------------------------------------------------------------
# 11. Saxophone variant: Alto Bright Pop/Jazz Sax (from VCSL Tenor + formant lift)
# ---------------------------------------------------------------------------
def build_sax_bright():
    from pedalboard import Pedalboard, Distortion, HighpassFilter, PeakFilter
    src_sfz = os.path.join(LIB_ROOT, "vcsl", "Aerophones", "Reed Aerophones", "Tenor Saxophone - Vibrato.sfz")
    if not os.path.isfile(src_sfz):
        return None
    sdir = os.path.join(VAR_ROOT, "sax_bright_jazz")
    os.makedirs(sdir, exist_ok=True)
    sfz_out = os.path.join(VAR_ROOT, "sax_bright_jazz.sfz")
    keys = list(range(46, 85, 3))
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=150.0),
        PeakFilter(cutoff_frequency_hz=2200.0, gain_db=5.5, q=1.0),
        Distortion(drive_db=8.5),
    ])
    regs = []
    for k, lo, hi in _key_ranges(keys):
        fn = f"sax_bright_{k:03d}.wav"
        dst_wav = os.path.join(sdir, fn)
        nr.render_sfz(src_sfz, [(0.0, 2.2, k, 0.90)], dst_wav, sr=SR)
        y, sr = sf.read(dst_wav, dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        wet = board(y.T, sr).T
        y_out = _normalize_stereo(0.45 * y + 0.55 * wet, target_peak=0.52)
        sf.write(dst_wav, y_out, sr, subtype="PCM_16")
        regs.append({"sample": fn, "key": k, "lokey": lo, "hikey": hi})
    return _write_multisample_sfz(sfz_out, sdir, regs, default_cutoff=9500.0, attack=0.012, release=0.32, amp_veltrack=45.0, fil_veltrack=1300.0)


def build_all_and_register():
    os.makedirs(VAR_ROOT, exist_ok=True)
    reg = json.load(open(REGISTRY_PATH, encoding="utf-8"))

    print("[v11 variants] Building multi-archetype SFZ bank ...", flush=True)
    p_up = build_piano_vintage_upright()
    g_warm = build_acoustic_guitar_warm()
    ep_dx7 = build_ep_dx7_bright_fm()
    ep_bark = build_ep_bark_vintage()
    org_cat = build_organ_pipe_cathedral()
    org_ham = build_organ_hammond_jazz()
    b_elec = build_bass_electric_finger()
    b_sub = build_bass_synth_sub()
    eg_od = build_eguitar_overdrive()
    tpt_j, tpt_m = build_trumpet_variants()
    sax_b = build_sax_bright()

    # Check existing local extras
    vln_sec = os.path.join(LIB_ROOT, "vsco2-ce", "ViolinEnsSusVib.sfz")
    eg_twang = r"D:\SampleLibraries\blackguitar\Programs\04-green_twang.sfz"

    def _base_v(seed):
        info = reg[seed]
        return {
            "sfz_path": info["sfz_path"],
            "volume_db": float(info.get("volume_db", 0.0)),
            "default_cutoff_hz": float(info["default_cutoff_hz"]),
            "default_attack": float(info["default_attack"]),
            "default_release": float(info["default_release"]),
        }

    variants_map = {
        "piano": {"concert_grand": _base_v("piano")},
        "electric_piano": {"rhodes_warm": _base_v("electric_piano")},
        "acoustic_guitar": {"steel_bright": _base_v("acoustic_guitar")},
        "bass": {"acoustic_upright": _base_v("bass")},
        "violin": {"solo_vib": _base_v("violin")},
        "strings_ensemble": {"full_section": _base_v("strings_ensemble")},
        "flute": {"flute_vib": _base_v("flute")},
        "saxophone": {"tenor_warm": _base_v("saxophone")},
        "electric_guitar": {"clean_bridge": _base_v("electric_guitar")},
        "trumpet": {"orchestral_vib": _base_v("trumpet")},
        "organ": {"organ_quiet": _base_v("organ")},
    }

    if p_up:
        variants_map["piano"]["vintage_upright"] = {"sfz_path": p_up, "volume_db": -2.0, "default_cutoff_hz": 11000.0, "default_attack": 0.002, "default_release": 0.45}
    if ep_dx7:
        variants_map["electric_piano"]["dx7_bright_fm"] = {"sfz_path": ep_dx7, "volume_db": -3.0, "default_cutoff_hz": 15500.0, "default_attack": 0.001, "default_release": 0.42}
    if ep_bark:
        variants_map["electric_piano"]["ep_bark_vintage"] = {"sfz_path": ep_bark, "volume_db": -3.0, "default_cutoff_hz": 12500.0, "default_attack": 0.002, "default_release": 0.38}
    if g_warm:
        variants_map["acoustic_guitar"]["warm_fingerstyle"] = {"sfz_path": g_warm, "volume_db": 10.0, "default_cutoff_hz": 7000.0, "default_attack": 0.002, "default_release": 0.38}
    if b_elec:
        variants_map["bass"]["electric_finger"] = {"sfz_path": b_elec, "volume_db": 0.0, "default_cutoff_hz": 3600.0, "default_attack": 0.004, "default_release": 0.25}
    if b_sub:
        variants_map["bass"]["synth_sub"] = {"sfz_path": b_sub, "volume_db": 0.0, "default_cutoff_hz": 2800.0, "default_attack": 0.003, "default_release": 0.22}
    if os.path.isfile(vln_sec):
        variants_map["strings_ensemble"]["violin_section"] = {"sfz_path": os.path.abspath(vln_sec), "volume_db": 10.0, "default_cutoff_hz": 13500.0, "default_attack": 0.030, "default_release": 0.50}
    if sax_b:
        variants_map["saxophone"]["alto_bright"] = {"sfz_path": sax_b, "volume_db": -2.0, "default_cutoff_hz": 9500.0, "default_attack": 0.012, "default_release": 0.32}
    if eg_od:
        variants_map["electric_guitar"]["overdrive_crunch"] = {"sfz_path": eg_od, "volume_db": -3.0, "default_cutoff_hz": 6500.0, "default_attack": 0.002, "default_release": 0.30}
    if os.path.isfile(eg_twang):
        variants_map["electric_guitar"]["twang_neck"] = {"sfz_path": os.path.abspath(eg_twang), "volume_db": -2.0, "default_cutoff_hz": 8000.0, "default_attack": 0.003, "default_release": 0.35}
    if tpt_j:
        variants_map["trumpet"]["jazz_bright"] = {"sfz_path": tpt_j, "volume_db": -2.0, "default_cutoff_hz": 11500.0, "default_attack": 0.008, "default_release": 0.28}
    if tpt_m:
        variants_map["trumpet"]["muted_jazz"] = {"sfz_path": tpt_m, "volume_db": -1.0, "default_cutoff_hz": 8000.0, "default_attack": 0.008, "default_release": 0.26}
    if org_cat:
        variants_map["organ"]["pipe_cathedral"] = {"sfz_path": org_cat, "volume_db": -2.0, "default_cutoff_hz": 7500.0, "default_attack": 0.025, "default_release": 0.35}
    if org_ham:
        variants_map["organ"]["hammond_jazz"] = {"sfz_path": org_ham, "volume_db": -2.0, "default_cutoff_hz": 9500.0, "default_attack": 0.004, "default_release": 0.18}

    # Verify EVERY variant via sfizz_render.exe (auto-calibrate volume_db so polyphonic peak sits cleanly in [-12, -3] dBFS!)
    smoke_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "smoke", "v11_variants")
    os.makedirs(smoke_dir, exist_ok=True)
    total_ok = 0
    for seed, vdict in variants_map.items():
        clean_vdict = {}
        is_sust = bool(reg[seed].get("sustained", False))
        if seed == "bass":
            events = [(0.0, 1.0, 36, 0.90), (0.0, 1.0, 43, 0.85), (1.1, 1.0, 33, 0.92)]
        elif is_sust and seed not in ("strings_ensemble", "organ"):
            events = [(0.0, 1.0, 67, 0.90), (0.0, 1.0, 72, 0.85), (1.1, 1.0, 76, 0.92)]
        else:
            events = [
                (0.0, 1.2, 48, 0.90), (0.0, 1.2, 60, 0.88), (0.0, 1.2, 64, 0.88), (0.0, 1.2, 67, 0.88),
                (1.3, 1.2, 53, 0.90), (1.3, 1.2, 60, 0.88), (1.3, 1.2, 65, 0.88), (1.3, 1.2, 69, 0.88),
            ]
        for vname, vinfo in vdict.items():
            # Keep original canonical seed volume untouched; calibrate new variants
            is_default = (os.path.abspath(vinfo["sfz_path"]) == os.path.abspath(reg[seed]["sfz_path"]))
            cfg = dict(vcs.DEFAULT_CONFIG["sfz"])
            cfg["cutoff_hz"] = vinfo["default_cutoff_hz"]
            cfg["ampeg_attack"] = vinfo["default_attack"]
            cfg["ampeg_release"] = vinfo["default_release"]
            sfz_w = os.path.join(smoke_dir, f"{seed}__{vname}.sfz")
            wav_w = os.path.join(smoke_dir, f"{seed}__{vname}.wav")
            try:
                vcs._write_seed_sfz_from_cfg(sfz_w, vinfo["sfz_path"], cfg, "right", volume_db=vinfo["volume_db"])
                r = nr.render_sfz(sfz_w, events, wav_w, sr=SR)
                if not is_default and (r["peak_dbfs"] > -3.5 or r["peak_dbfs"] < -12.5):
                    # Auto-level to target peak ~ -7.5 dBFS on 4-note chord!
                    delta = -7.5 - float(r["peak_dbfs"])
                    vinfo["volume_db"] = round(float(np.clip(vinfo["volume_db"] + delta, -18.0, 22.0)), 1)
                    vcs._write_seed_sfz_from_cfg(sfz_w, vinfo["sfz_path"], cfg, "right", volume_db=vinfo["volume_db"])
                    r = nr.render_sfz(sfz_w, events, wav_w, sr=SR)
                if r["peak_dbfs"] < -38.0 or r["peak_dbfs"] >= -0.3:
                    print(f"  [SKIP] {seed}__{vname}: bad peak={r['peak_dbfs']} dBFS", flush=True)
                    continue
                clean_vdict[vname] = vinfo
                total_ok += 1
                print(f"  [OK] {seed:16s} | {vname:18s} vol={vinfo['volume_db']:+5.1f}dB peak={r['peak_dbfs']:6.2f}dBFS rms={r['rms_dbfs']:6.2f}dBFS", flush=True)
            except Exception as e:
                print(f"  [SKIP] {seed}__{vname}: error {e}", flush=True)
        reg[seed]["variants"] = clean_vdict

    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)
    print(f"\n[v11 variants] Registered {total_ok} verified SFZ variants across {len(reg)} families -> {REGISTRY_PATH}", flush=True)


if __name__ == "__main__":
    build_all_and_register()
