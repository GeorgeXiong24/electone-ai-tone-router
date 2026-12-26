"""Bounded VoiceConfig schema, validator/clamper, and deterministic SFZ compiler (Phase 1.0)."""
import copy
import json
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402
import tone_paths  # noqa: E402
import stem_cleaner  # noqa: E402
import anchor_extract as ae  # noqa: E402
import anchor_resynth as ar  # noqa: E402
import native_render as nr  # noqa: E402
import build_song_tone as bst  # noqa: E402

PARAM_BOUNDS = {
    "cleaning": {
        "bleed_strength": (0.0, 0.9),
        "hpss_keep_percussive": (0.0, 1.0),
        "mad_thresh": (1.5, 3.5),
    },
    "sampling": {
        "comb_cents": (18.0, 45.0),
        "comb_attenuate_db": (15.0, 40.0),
        "attack_keep_ms": (10.0, 60.0),
        "sustain_len_s": (1.2, 2.8),
    },
    "sfz": {
        "cutoff_hz": (400.0, 16000.0),
        "hpf_hz": (20.0, 500.0),
        "fil_veltrack": (0.0, 3600.0),
        "amp_veltrack": (10.0, 100.0),
        "ampeg_attack": (0.001, 0.25),
        "ampeg_release": (0.08, 1.4),
        "resonance": (0.0, 6.0),
        "eq1_freq": (55.0, 400.0),
        "eq1_bw": (0.4, 3.0),
        "eq1_db": (-12.0, 12.0),
        "eq2_freq": (280.0, 2600.0),
        "eq2_bw": (0.4, 3.0),
        "eq2_db": (-12.0, 12.0),
        "eq3_freq": (1600.0, 9000.0),
        "eq3_bw": (0.4, 3.0),
        "eq3_db": (-12.0, 14.0),
        "eq4_freq": (1800.0, 10000.0),
        "eq4_bw": (0.5, 2.5),
        "eq4_db": (-12.0, 14.0),
        "lfo_vibrato_cents": (0.0, 25.0),
        "lfo_vibrato_hz": (3.5, 6.5),
    },
}

DEFAULT_CONFIG = {
    "engine": "anchor_sfz",
    "seed_instrument": "none",
    "seed_variant": "default",
    "cleaning": {
        "bleed_strength": 0.50,
        "hpss_keep_percussive": 0.35,
        "mad_thresh": 2.5,
    },
    "sampling": {
        "comb_cents": 30.0,
        "comb_attenuate_db": 24.0,
        "attack_keep_ms": 24.0,
        "sustain_len_s": 1.9,
    },
    "sfz": {
        "cutoff_hz": 5500.0,
        "hpf_hz": 35.0,
        "fil_veltrack": 1800.0,
        "amp_veltrack": 45.0,
        "ampeg_attack": 0.003,
        "ampeg_release": 0.30,
        "resonance": 0.5,
        "eq1_type": "peak",
        "eq1_freq": 110.0,
        "eq1_bw": 1.0,
        "eq1_db": 0.0,
        "eq2_freq": 750.0,
        "eq2_bw": 1.0,
        "eq2_db": 0.0,
        "eq3_freq": 4000.0,
        "eq3_bw": 1.0,
        "eq3_db": 0.0,
        "eq4_type": "hshelf",
        "eq4_freq": 5500.0,
        "eq4_bw": 1.0,
        "eq4_db": 0.0,
        "lfo_vibrato_cents": 0.0,
        "lfo_vibrato_hz": 5.0,
    },
}

ALLOWED_ENGINES = {"anchor_sfz", "seed_sfz", "vital_wavetable", "piano_seed"}
ALLOWED_SEEDS = {
    "none", "piano", "electric_piano", "acoustic_guitar", "bass",
    "violin", "strings_ensemble", "flute", "saxophone",
    "electric_guitar", "trumpet", "organ",
}
SEED_REGISTRY_PATH = os.path.join(_cache_env.WORKSPACE, "libraries", "seed_registry.json")

_KB_MAP = {
    "right": "右手", "upper": "右手", "右手": "右手",
    "left": "左手", "lower": "左手", "左手": "左手",
    "pedal": "脚", "脚": "脚",
}


def validate_and_clamp(cfg):
    """Validate and clamp a VoiceConfig dict against PARAM_BOUNDS.

    Returns `(clean_cfg, clamped_keys)`.
    """
    out = copy.deepcopy(DEFAULT_CONFIG)
    clamped = []
    if not isinstance(cfg, dict):
        return out, ["<root>"]

    eng = cfg.get("engine", DEFAULT_CONFIG["engine"])
    if eng not in ALLOWED_ENGINES:
        clamped.append("engine")
        eng = "anchor_sfz"
    out["engine"] = eng

    seed = cfg.get("seed_instrument", DEFAULT_CONFIG["seed_instrument"])
    if seed not in ALLOWED_SEEDS:
        clamped.append("seed_instrument")
        seed = "none"
    out["seed_instrument"] = seed

    svar = cfg.get("seed_variant", "default")
    out["seed_variant"] = str(svar) if isinstance(svar, str) and svar.strip() else "default"

    # Preserve discrete EQ band filter types (peak / lshelf / hshelf)
    src_sfz_raw = cfg.get("sfz") if isinstance(cfg.get("sfz"), dict) else {}
    for tk, allowed_t, def_t in (
        ("eq1_type", ("peak", "lshelf"), "peak"),
        ("eq4_type", ("peak", "hshelf"), "hshelf"),
    ):
        tv = str(src_sfz_raw.get(tk, def_t)).lower().strip()
        out["sfz"][tk] = tv if tv in allowed_t else def_t

    for sec, bounds_map in PARAM_BOUNDS.items():
        src_sec = cfg.get(sec)
        if not isinstance(src_sec, dict):
            continue
        for key, (lo, hi) in bounds_map.items():
            if key not in src_sec:
                continue
            try:
                val = float(src_sec[key])
                if not np.isfinite(val):
                    raise ValueError("non-finite")
            except Exception:
                clamped.append(f"{sec}.{key}")
                continue
            if val < lo or val > hi:
                clamped.append(f"{sec}.{key}")
                val = float(np.clip(val, lo, hi))
            out[sec][key] = round(val, 5)

    # Instrument-preserving bounds for seed_sfz (v11: allow darker cutoffs & 4-band shelf/peak sculpting)
    if out["engine"] == "seed_sfz":
        if out["seed_instrument"] in ("violin", "strings_ensemble", "flute"):
            min_cut = 2800.0
        elif out["seed_instrument"] == "trumpet":
            min_cut = 2000.0
        elif out["seed_instrument"] in ("electric_piano", "organ"):
            min_cut = 900.0
        elif out["seed_instrument"] in ("piano", "acoustic_guitar", "saxophone"):
            min_cut = 1400.0
        elif out["seed_instrument"] == "electric_guitar":
            min_cut = 1200.0
        elif out["seed_instrument"] == "bass":
            min_cut = 550.0
        else:
            min_cut = 900.0
        if out["sfz"]["cutoff_hz"] < min_cut:
            out["sfz"]["cutoff_hz"] = min_cut
            clamped.append("sfz.cutoff_hz (anti-muffle)")
        for eq_k in ("eq1_db", "eq2_db", "eq3_db", "eq4_db"):
            v = out["sfz"][eq_k]
            hi_eq = 14.0 if (out["seed_instrument"] == "electric_piano" and eq_k in ("eq3_db", "eq4_db")) else 12.0
            if v < -12.0 or v > hi_eq:
                out["sfz"][eq_k] = float(np.clip(v, -12.0, hi_eq))
                clamped.append(f"sfz.{eq_k} (seed-bounds)")
        if out["seed_instrument"] in ("violin", "strings_ensemble", "flute", "trumpet"):
            if out["sfz"]["eq3_db"] < -8.0:
                out["sfz"]["eq3_db"] = -8.0
                clamped.append("sfz.eq3_db (preserve-air)")
            if out["sfz"]["eq1_db"] > 4.0:
                out["sfz"]["eq1_db"] = 4.0
                clamped.append("sfz.eq1_db (no-rumble)")
    else:
        min_cut = 2200.0
        if out["sfz"]["cutoff_hz"] < min_cut:
            out["sfz"]["cutoff_hz"] = min_cut
            clamped.append("sfz.cutoff_hz (anti-muffle)")

    return out, clamped


def _write_sfz_from_cfg(sfz_path, samples, sfz_cfg, keyboard, volume_db=10.0):
    """Write SFZ 2.0 instrument with bounded <global> opcodes and full-span outer regions."""
    amp_pct = 100.0 * (10.0 ** (float(volume_db) / 20.0))
    lines = [
        "// electone-ai-tone-router : AI-planned SFZ instrument",
        f"// keyboard={keyboard}  keys={min(samples)}..{max(samples)}",
        "<global>",
        f"amplitude={amp_pct:.1f}",
        f"amp_veltrack={sfz_cfg['amp_veltrack']:g}",
        "fil_type=lpf_2p",
        f"cutoff={sfz_cfg['cutoff_hz']:g}",
        f"fil_veltrack={sfz_cfg['fil_veltrack']:g}",
        f"resonance={sfz_cfg['resonance']:g}",
        "fil2_type=hpf_2p",
        f"cutoff2={sfz_cfg.get('hpf_hz', 35.0):g}",
        f"ampeg_attack={sfz_cfg['ampeg_attack']:g}",
        f"ampeg_release={sfz_cfg['ampeg_release']:g}",
        f"eq1_freq={sfz_cfg.get('eq1_freq', 110.0):g} eq1_bw=1.0 eq1_gain={sfz_cfg['eq1_db']:.2f}",
        f"eq2_freq={sfz_cfg.get('eq2_freq', 750.0):g} eq2_bw=1.0 eq2_gain={sfz_cfg['eq2_db']:.2f}",
        f"eq3_freq={sfz_cfg.get('eq3_freq', 4000.0):g} eq3_bw=1.0 eq3_gain={sfz_cfg['eq3_db']:.2f}",
        "<group>",
    ]
    keys = sorted(samples)
    for i, key in enumerate(keys):
        lokey = 0 if i == 0 else key
        hikey = 127 if i == len(keys) - 1 else key
        lines.append(
            f"<region> sample={samples[key]} pitch_keycenter={key} "
            f"lokey={lokey} hikey={hikey} loop_mode=one_shot"
        )
    os.makedirs(os.path.dirname(os.path.abspath(sfz_path)), exist_ok=True)
    with open(sfz_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return sfz_path


def _expand_sfz_includes(sfz_path, depth=0):
    """Recursively inline #include directives relative to each SFZ file's dir."""
    if depth > 4 or not os.path.isfile(sfz_path):
        return []
    base_dir = os.path.dirname(os.path.abspath(sfz_path))
    out_lines = []
    with open(sfz_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r'^\s*#include\s+"([^"]+)"', line)
            if m:
                inc_path = os.path.normpath(os.path.join(base_dir, m.group(1)))
                out_lines.extend(_expand_sfz_includes(inc_path, depth + 1))
            else:
                out_lines.append(line.rstrip("\r\n"))
    return out_lines


def _write_seed_sfz_from_cfg(out_sfz, seed_sfz_path, sfz_cfg, keyboard, volume_db=0.0):
    """Wrap a registered multi-sample seed SFZ with AI-planned <global> shaping opcodes."""
    raw_lines = _expand_sfz_includes(seed_sfz_path)
    seed_dir = os.path.dirname(os.path.abspath(seed_sfz_path))
    dp_abs = seed_dir

    # Detect existing default_path= in the seed SFZ and resolve it
    body_lines = []
    strip_prefixes = (
        "default_path=", "cutoff=", "fil_type=", "fil_veltrack=",
        "fil2_type=", "cutoff2=",
        "resonance=", "eq1_", "eq2_", "eq3_", "eq4_",
        "lfo01_pitch=", "lfo01_freq=",
        "<control>", "<global>",
    )
    in_global = False
    for ln in raw_lines:
        s = ln.strip()
        low = s.lower()
        if low.startswith("<control>") or low.startswith("<global>"):
            in_global = low.startswith("<global>")
            continue
        if low.startswith("<group>") or low.startswith("<region>") or low.startswith("<master>") or low.startswith("<curve>"):
            in_global = False
        if low.startswith("default_path="):
            rel_dp = s.split("=", 1)[1].strip()
            dp_abs = os.path.normpath(os.path.join(seed_dir, rel_dp))
            continue
        if in_global and (low.startswith("ampeg_attack=") or low.startswith("ampeg_release=") or low.startswith("amp_veltrack=") or low.startswith("volume=")):
            continue
        # Remove conflicting global shaping opcodes so AI params take effect
        if any(low.startswith(p) for p in strip_prefixes):
            continue
        body_lines.append(ln)

    dp_fwd = dp_abs.replace("\\", "/")
    if not dp_fwd.endswith("/"):
        dp_fwd += "/"

    vib_cents = float(sfz_cfg.get("lfo_vibrato_cents", 0.0))
    vib_hz = float(sfz_cfg.get("lfo_vibrato_hz", 5.0))

    amp_pct = 100.0 * (10.0 ** (float(volume_db) / 20.0))
    header = [
        "// electone-ai-tone-router : AI-shaped seed SFZ instrument",
        f"// keyboard={keyboard}  source={os.path.basename(seed_sfz_path)}",
        "<control>",
        f"default_path={dp_fwd}",
        "<global>",
        f"amplitude={amp_pct:.1f}",
        f"amp_veltrack={sfz_cfg['amp_veltrack']:g}",
        "fil_type=lpf_2p",
        f"cutoff={sfz_cfg['cutoff_hz']:g}",
        f"fil_veltrack={sfz_cfg['fil_veltrack']:g}",
        f"resonance={sfz_cfg['resonance']:g}",
        "fil2_type=hpf_2p",
        f"cutoff2={sfz_cfg.get('hpf_hz', 35.0):g}",
        f"ampeg_attack={sfz_cfg['ampeg_attack']:g}",
        f"ampeg_release={sfz_cfg['ampeg_release']:g}",
        (
            (f"eq1_type={sfz_cfg['eq1_type']} " if sfz_cfg.get("eq1_type", "peak") != "peak" else "")
            + f"eq1_freq={sfz_cfg.get('eq1_freq', 110.0):g} eq1_bw={sfz_cfg.get('eq1_bw', 1.0):g} eq1_gain={sfz_cfg['eq1_db']:.2f}"
        ),
        f"eq2_freq={sfz_cfg.get('eq2_freq', 750.0):g} eq2_bw={sfz_cfg.get('eq2_bw', 1.0):g} eq2_gain={sfz_cfg['eq2_db']:.2f}",
        f"eq3_freq={sfz_cfg.get('eq3_freq', 4000.0):g} eq3_bw={sfz_cfg.get('eq3_bw', 1.0):g} eq3_gain={sfz_cfg['eq3_db']:.2f}",
    ]
    if abs(float(sfz_cfg.get("eq4_db", 0.0))) > 0.05:
        eq4_t = sfz_cfg.get("eq4_type", "hshelf")
        header.append(
            (f"eq4_type={eq4_t} " if eq4_t != "peak" else "")
            + f"eq4_freq={sfz_cfg.get('eq4_freq', 5500.0):g} eq4_bw={sfz_cfg.get('eq4_bw', 1.0):g} eq4_gain={float(sfz_cfg.get('eq4_db', 0.0)):.2f}"
        )
    if vib_cents > 0.1:
        header += [
            f"lfo01_pitch={vib_cents:.2f}",
            f"lfo01_freq={vib_hz:.2f}",
        ]

    # Insert our <global> block cleanly before the seed body (if seed has <global>, merge under it)
    os.makedirs(os.path.dirname(os.path.abspath(out_sfz)), exist_ok=True)
    with open(out_sfz, "w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n\n" + "\n".join(body_lines) + "\n")
    return out_sfz


def _phrase_for_keyboard(kb_cn, seed_instrument="none"):
    if seed_instrument in ("violin", "strings_ensemble", "flute", "saxophone", "trumpet"):
        # Sustained, legato melodic phrase so bowed/wind seeds play their real sustain
        return [
            (0.0, 1.05, 64, 0.85),
            (1.10, 1.05, 67, 0.85),
            (2.20, 1.15, 69, 0.88),
            (3.40, 1.25, 72, 0.90),
            (4.70, 1.25, 71, 0.85),
        ]
    if kb_cn == "右手":
        return bst.upper_phrase()
    if kb_cn == "左手":
        return [(s, d, m + bst.CFG["lower_transpose"], v)
                for (s, d, m, v) in bst.lower_phrase()]
    return bst.pedal_phrase()


def _estimate_stem_median_midi(wav_path):
    """Estimate the median pitched MIDI note of the loudest 5s slice of a cleaned stem."""
    try:
        import librosa
        import perceptual_eval as pe
        y = pe._load_active_slice(wav_path, sr=22050, max_sec=5.0)
        if len(y) < 4096:
            return None
        f0 = librosa.yin(y, fmin=45.0, fmax=1600.0, sr=22050, frame_length=2048, hop_length=512)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        m = min(len(f0), len(rms))
        f0, rms = f0[:m], rms[:m]
        rms_med = float(np.median(rms))
        mask = (rms >= rms_med) & (f0 >= 50.0) & (f0 <= 1500.0) & np.isfinite(f0)
        if int(np.sum(mask)) < 5:
            return None
        midis = librosa.hz_to_midi(f0[mask])
        return float(np.median(midis))
    except Exception:
        return None


_SEED_MIDI_BOUNDS = {
    "bass": (28, 64),
    "acoustic_guitar": (40, 84),
    "electric_guitar": (40, 84),
    "violin": (55, 96),
    "strings_ensemble": (36, 96),
    "flute": (60, 96),
    "saxophone": (46, 84),
    "trumpet": (52, 86),
    "piano": (36, 96),
    "electric_piano": (36, 96),
    "organ": (36, 96),
}

_CHORDAL_SEEDS = {"piano", "electric_piano", "acoustic_guitar", "electric_guitar", "strings_ensemble", "organ"}


def _transcribe_polyphonic_cqt(seg, sr, lo, hi, max_notes=4):
    """Lightweight multi-F0 CQT peak-picking with 2nd/3rd harmonic suppression."""
    import librosa
    if len(seg) < 1024:
        return []
    n_bins = int(hi - lo + 1)
    if n_bins < 6:
        return []
    C = np.abs(librosa.cqt(
        seg, sr=sr, fmin=float(librosa.midi_to_hz(lo)),
        n_bins=n_bins, bins_per_octave=12, hop_length=256,
    ))
    spec = np.median(C, axis=1)
    if spec.max() <= 1e-8:
        return []
    db = 20.0 * np.log10(spec / (spec.max() + 1e-12) + 1e-12)
    peaks = []
    for i in range(n_bins):
        if db[i] < -14.0:
            continue
        left = db[i - 1] if i > 0 else -120.0
        right = db[i + 1] if i + 1 < n_bins else -120.0
        if db[i] >= left and db[i] >= right:
            midi_cand = int(lo + i)
            # Fundamental-preference check: promote octave below if within 9.0 dB
            if i >= 12 and (db[i] - db[i - 12]) <= 9.0:
                midi_cand = int(lo + i - 12)
                peaks.append((float(db[i - 12]) + 1.0, midi_cand))
            else:
                peaks.append((float(db[i]), midi_cand))
    peaks.sort(reverse=True)

    accepted = []
    for db_val, midi in peaks:
        # Suppress adjacent semitone leakage
        if any(abs(midi - a_m) <= 1 for _d, a_m in accepted):
            continue
        # Suppress 2nd (+12) and 3rd (+19) harmonics if weaker by > 3 dB than fundamental
        is_harm = False
        for a_db, a_m in accepted:
            if (midi - a_m) in (12, 19, 24) and (a_db - db_val) > 3.0:
                is_harm = True
                break
        if is_harm:
            continue
        accepted.append((db_val, midi))
        if len(accepted) >= max_notes:
            break
    return [m for _d, m in accepted]


def _pitch_match_events(events, target_midi, seed_instrument):
    """Shift audition phrase MIDI notes to match the target stem's pitch register."""
    if target_midi is None or not events:
        return events
    lo, hi = _SEED_MIDI_BOUNDS.get(seed_instrument, (36, 96))
    notes = [m for _, _, m, _ in events]
    phrase_med = float(np.median(notes))
    shift = int(round(float(target_midi) - phrase_med))
    min_n, max_n = min(notes), max(notes)
    shift = max(shift, lo - min_n)
    shift = min(shift, hi - max_n)
    return [(s, d, int(np.clip(m + shift, lo, hi)), v) for (s, d, m, v) in events]


def _clamp_events_to_seed(events, seed_instrument):
    lo, hi = _SEED_MIDI_BOUNDS.get(seed_instrument, (36, 96))
    return [(s, d, int(np.clip(m, lo, hi)), v) for (s, d, m, v) in events]


def _pick_cqt_chord_notes(spec, cqt_lo, max_notes=4):
    """Pick clean polyphonic chord peaks from a full-clip CQT slice without octave-down collapse."""
    if spec.max() <= 1e-8:
        return []
    db = 20.0 * np.log10(spec / (spec.max() + 1e-12) + 1e-12)
    n_bins = len(db)
    peaks = []
    for bi in range(n_bins):
        if db[bi] < -12.0:
            continue
        left = db[bi - 1] if bi > 0 else -120.0
        right = db[bi + 1] if bi + 1 < n_bins else -120.0
        if db[bi] >= left and db[bi] >= right:
            peaks.append((float(db[bi]), int(cqt_lo + bi)))
    peaks.sort(reverse=True)

    accepted = []
    for db_val, midi in peaks:
        if any(abs(midi - a_m) <= 1 for _d, a_m in accepted):
            continue
        # Suppress 2nd (+12), 3rd (+19), and 4th (+24) harmonics of stronger fundamentals
        if any((midi - a_m) in (12, 19, 24) and (a_db - db_val) > 2.5 for a_db, a_m in accepted):
            continue
        accepted.append((db_val, midi))
        if len(accepted) >= max_notes:
            break
    return [m for _d, m in accepted]


def _transcribe_stem_phrase(cleaned_wav, stem, seed_instrument, kb_cn="右手"):
    """Transcribe the loudest 5s slice of a cleaned stem into a playable MIDI event list.

    Uses full-clip CQT (single transform over the full 5s active window, eliminating
    short-slice low-frequency smearing and octave-down collapse) for chordal seeds,
    and `librosa.yin` for monophonic/bass lines.
    """
    try:
        import librosa
        import perceptual_eval as pe
        sr = 22050
        y = pe._load_active_slice(cleaned_wav, sr=sr, max_sec=5.0)
        if len(y) < 4096:
            return _pitch_match_events(_phrase_for_keyboard(kb_cn, seed_instrument=seed_instrument), None, seed_instrument)

        is_bass = (stem == "bass" or seed_instrument == "bass")
        fmin, fmax = (40.0, 450.0) if is_bass else (80.0, 1400.0)
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=True, delta=0.07)
        if len(onsets) < 3:
            onsets = np.arange(0.0, 4.5, 0.45)

        g_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
        lo, hi = _SEED_MIDI_BOUNDS.get(seed_instrument, (36, 96))

        # Compute full-clip CQT ONCE for chordal seeds (avoids short-slice n_fft warnings)
        hop = 256
        C_full = None
        cqt_lo = lo
        if seed_instrument in _CHORDAL_SEEDS and not is_bass:
            # Keep full register up to MIDI 96 (C7) for keyboard/organ/strings seeds so high
            # upper-register voices (e.g. organ stops / high flute-like partials) are never truncated;
            # only cap acoustic_guitar at G5 (79) where upper harmonics can masquerade as frets.
            cqt_hi = min(hi, 79) if seed_instrument == "acoustic_guitar" else hi
            n_bins = int(cqt_hi - cqt_lo + 1)
            if n_bins >= 12:
                C_full = np.abs(librosa.cqt(
                    y, sr=sr, fmin=float(librosa.midi_to_hz(cqt_lo)),
                    n_bins=n_bins, bins_per_octave=12, hop_length=hop,
                ))

        raw_events = []
        for idx in range(len(onsets)):
            t0 = float(onsets[idx])
            t1 = float(onsets[idx + 1]) if idx + 1 < len(onsets) else 5.0
            t1 = min(5.0, t1)
            if t1 - t0 < 0.08:
                continue
            i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
            seg = y[i0:i1]
            if len(seg) < 512:
                continue
            seg_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-12
            if seg_rms < 0.15 * g_rms:
                continue
            flen = min(2048, len(seg))
            if flen < 512:
                continue
            dur = float(min(1.6, max(0.14, t1 - t0)))
            vel = float(np.clip(0.45 + 0.45 * (seg_rms / (g_rms + 1e-8)), 0.45, 0.95))

            notes = []
            if C_full is not None:
                f0_c = max(0, int(round(t0 * sr / hop)))
                f1_c = min(C_full.shape[1], max(f0_c + 1, int(round(t1 * sr / hop))))
                spec = np.median(C_full[:, f0_c:f1_c], axis=1)
                notes = _pick_cqt_chord_notes(spec, cqt_lo, max_notes=4)
            if not notes:
                f0 = librosa.yin(seg, fmin=fmin, fmax=fmax, sr=sr, frame_length=flen)
                voiced = f0[(f0 >= fmin * 1.05) & (f0 <= fmax * 0.95) & np.isfinite(f0)]
                if len(voiced) > 0:
                    notes = [int(np.clip(round(float(np.median(librosa.hz_to_midi(voiced)))), lo, hi))]
            for m_note in notes:
                raw_events.append((seg_rms, round(t0, 4), round(dur, 4), int(m_note), round(vel, 3)))

        if len(raw_events) > 64:
            raw_events.sort(key=lambda x: x[0], reverse=True)
            raw_events = raw_events[:64]
            raw_events.sort(key=lambda x: x[1])

        events = [(t0, dur, m, vel) for (_rms, t0, dur, m, vel) in raw_events]
        if len(events) >= 2:
            return events
    except Exception:
        pass
    target_midi = _estimate_stem_median_midi(cleaned_wav)
    return _pitch_match_events(_phrase_for_keyboard(kb_cn, seed_instrument=seed_instrument), target_midi, seed_instrument)


def select_best_transcription(song, keyboard, stem, seed_instrument, cleaned_wav, cfg_template, work_dir):
    """Dual-Transcriber Best-Alignment (deep_v11): pick tighter MIDI phrase between basic-pitch ONNX and CQT/YIN.

    Only affects the temporary audition phrase used to compare/shape the SFZ patch against
    the real stem (~200 ms total). Bass stems keep physical `yin` F0 tracking which avoids
    sub-bass octave double-triggering; non-bass stems compare `basic-pitch` vs full-clip CQT
    using real rendered alignment (`local_score` + `env_corr` + `attack_delta_ms`).
    """
    kb_cn = _KB_MAP.get(keyboard, "右手")
    ev_cqt = _transcribe_stem_phrase(cleaned_wav, stem, seed_instrument, kb_cn=kb_cn)
    if stem == "bass" or seed_instrument == "bass":
        return ev_cqt, "yin_bass"
    try:
        import perceptual_eval as pe
        import midi_transcriber as mt
        y22 = pe._load_active_slice(cleaned_wav, sr=22050, max_sec=5.0)
        lo, hi = _SEED_MIDI_BOUNDS.get(seed_instrument, (36, 96))
        is_mono = seed_instrument in ("flute", "trumpet", "saxophone", "violin")
        ev_bp = mt.transcribe_audio_basic_pitch(y22, min_midi=lo, max_midi=hi, monophonic=is_mono)
        if not ev_bp or len(ev_bp) < 2:
            return ev_cqt, "cqt_fallback"

        t_dir = os.path.join(work_dir, "_transcribe_ab")
        b_cqt = compile_and_render(
            song, keyboard, stem, cfg_template, os.path.join(t_dir, "cqt"),
            cached_clean_wav=cleaned_wav, cached_events=ev_cqt,
        )
        b_bp = compile_and_render(
            song, keyboard, stem, cfg_template, os.path.join(t_dir, "bp"),
            cached_clean_wav=cleaned_wav, cached_events=ev_bp,
        )
        m_cqt = pe.evaluate_pair(
            cleaned_wav, b_cqt["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=False, seed_instrument=seed_instrument,
        )
        m_bp = pe.evaluate_pair(
            cleaned_wav, b_bp["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=False, seed_instrument=seed_instrument,
        )
        import shutil
        shutil.rmtree(t_dir, ignore_errors=True)
        # Prefer basic-pitch whenever it improves or matches alignment cleanly
        sc_cqt = float(m_cqt["local_score"]) + 4.0 * float(m_cqt["env_corr"])
        sc_bp = float(m_bp["local_score"]) + 4.0 * float(m_bp["env_corr"])
        if sc_bp >= sc_cqt - 0.3 and not m_bp.get("clipping"):
            return ev_bp, "basic_pitch_onnx"
        return ev_cqt, "full_cqt"
    except Exception:
        return ev_cqt, "cqt_fallback"


def compile_and_render(song, keyboard, stem, cfg, iter_dir,
                       cached_clean_wav=None, cached_anchors=None,
                       cached_target_midi=None, cached_events=None):
    """Clean stem -> build SFZ (anchor_sfz or seed_sfz) -> render 1:1 via sfizz_cli."""
    import soundfile as sf

    clean_cfg, clamped = validate_and_clamp(cfg)
    kb_cn = _KB_MAP.get(keyboard, "左手")
    os.makedirs(iter_dir, exist_ok=True)

    stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
    if cached_clean_wav and os.path.isfile(cached_clean_wav):
        cleaned_wav = cached_clean_wav
        clean_rep = {"cleaned_wav": cleaned_wav, "cached": True}
    else:
        clean_rep = stem_cleaner.clean_stem(
            stem_dir,
            stem,
            bleed_strength=clean_cfg["cleaning"]["bleed_strength"],
            hpss_keep_percussive=clean_cfg["cleaning"]["hpss_keep_percussive"],
            mad_thresh=clean_cfg["cleaning"]["mad_thresh"],
            out_dir=os.path.join(iter_dir, "cleaned"),
            song_name=song,
        )
        cleaned_wav = clean_rep["cleaned_wav"]

    slug = tone_paths.song_slug(song)
    sfz_path = os.path.join(iter_dir, f"{slug}_{tone_paths.ascii_keyboard(kb_cn)}.sfz")

    if clean_cfg["engine"] == "seed_sfz":
        if not os.path.isfile(SEED_REGISTRY_PATH):
            raise FileNotFoundError(f"Missing seed registry: {SEED_REGISTRY_PATH}")
        registry = json.load(open(SEED_REGISTRY_PATH, encoding="utf-8"))
        seed_name = clean_cfg["seed_instrument"]
        if seed_name not in registry:
            raise ValueError(f"Unknown seed_instrument: {seed_name}")
        seed_info = registry[seed_name]
        svar = clean_cfg.get("seed_variant", "default")
        v_map = seed_info.get("variants", {}) if isinstance(seed_info.get("variants"), dict) else {}
        if svar and svar != "default" and svar in v_map:
            src_sfz = v_map[svar]["sfz_path"]
            src_vol = float(v_map[svar].get("volume_db", seed_info.get("volume_db", 0.0)))
        else:
            src_sfz = seed_info["sfz_path"]
            src_vol = float(seed_info.get("volume_db", 0.0))
        _write_seed_sfz_from_cfg(
            sfz_path,
            src_sfz,
            clean_cfg["sfz"],
            kb_cn,
            volume_db=src_vol,
        )

        if cached_events is not None:
            events = _clamp_events_to_seed(cached_events, seed_name)
        else:
            events = _transcribe_stem_phrase(cleaned_wav, stem, seed_name, kb_cn=kb_cn)
        target_midi = cached_target_midi if cached_target_midi is not None else float(np.median([m for _, _, m, _ in events]))
        aud_wav = os.path.join(iter_dir, "audition.wav")
        render_info = nr.render_sfz(sfz_path, events, aud_wav, sr=tc.SR)
        return {
            "config": clean_cfg,
            "clamped": clamped,
            "sfz_path": os.path.abspath(sfz_path),
            "audition_wav": render_info["wav_path"],
            "cleaned_wav": cleaned_wav,
            "clean_report": clean_rep,
            "render_info": render_info,
            "target_midi": target_midi,
            "events": events,
            "n_anchors_kept": 0,
            "n_anchors_dropped": 0,
            "anchor_midis": [],
            "anchors_raw": [],
        }
    y_clean, sr = sf.read(cleaned_wav, dtype="float64", always_2d=False)
    if y_clean.ndim > 1:
        y_clean = y_clean.mean(axis=1)

    # Apply sampling parameters to anchor_resynth.CFG temporarily
    samp_cfg = clean_cfg["sampling"]
    old_cfg = dict(ar.CFG)
    try:
        ar.CFG["comb_cents"] = samp_cfg["comb_cents"]
        ar.CFG["comb_attenuate_db"] = samp_cfg["comb_attenuate_db"]
        ar.CFG["attack_ms"] = (
            max(8.0, samp_cfg["attack_keep_ms"] * 0.6),
            max(14.0, samp_cfg["attack_keep_ms"] * 1.4),
        )
        ar.CFG["sustain_len_s"] = samp_cfg["sustain_len_s"]

        if cached_anchors:
            anchors_raw = [copy.deepcopy(a) for a in cached_anchors]
            dropped = []
        else:
            anchors_extracted = ae.extract_anchors(y_clean, sr=sr, n_anchors=4)
            if not anchors_extracted:
                raise RuntimeError(f"No valid pitch anchors found in cleaned {stem} stem")
            anchors_raw = [copy.deepcopy(a) for a in anchors_extracted]
            dropped = []

        anchors = [copy.deepcopy(a) for a in anchors_raw]
        for a in anchors:
            ar.prepare_anchor_fragment(a, y_clean, sr)
        anchors = [a for a in anchors if "_seg" in a]
        if not cached_anchors:
            anchors, dropped = stem_cleaner.filter_outlier_anchors(
                anchors, mad_thresh=clean_cfg["cleaning"]["mad_thresh"]
            )
            kept_midis = {round(float(a["midi"]), 3) for a in anchors}
            anchors_raw = [a for a in anchors_raw if round(float(a["midi"]), 3) in kept_midis]
        if not anchors:
            raise RuntimeError("All anchors filtered out")

        lo, hi = tc.key_range(kb_cn)
        samp_dir = os.path.join(iter_dir, "samples")
        os.makedirs(samp_dir, exist_ok=True)
        samples = {}
        for key in range(lo, hi + 1):
            anchor = min(anchors, key=lambda a: abs(a["midi"] - key))
            y_note = ar.resynthesize_note(anchor, key, sr=sr)
            fname = f"k{key:03d}.wav"
            tc.save_wav16(os.path.join(samp_dir, fname), y_note, sr)
            samples[key] = f"samples/{fname}"
    finally:
        ar.CFG.update(old_cfg)

    slug = tone_paths.song_slug(song)
    sfz_path = os.path.join(iter_dir, f"{slug}_{tone_paths.ascii_keyboard(kb_cn)}.sfz")
    _write_sfz_from_cfg(sfz_path, samples, clean_cfg["sfz"], kb_cn)

    events = _phrase_for_keyboard(kb_cn)
    aud_wav = os.path.join(iter_dir, "audition.wav")
    render_info = nr.render_sfz(sfz_path, events, aud_wav, sr=sr)

    return {
        "config": clean_cfg,
        "clamped": clamped,
        "sfz_path": os.path.abspath(sfz_path),
        "audition_wav": render_info["wav_path"],
        "cleaned_wav": cleaned_wav,
        "clean_report": clean_rep,
        "render_info": render_info,
        "n_anchors_kept": len(anchors),
        "n_anchors_dropped": len(dropped),
        "anchor_midis": [round(float(a["midi"]), 1) for a in anchors],
        "anchors_raw": anchors_raw,
    }


if __name__ == "__main__":
    # Quick clamping sanity test
    bad = {
        "engine": "invalid_engine",
        "cleaning": {"bleed_strength": 5.0, "hpss_keep_percussive": -1.0},
        "sfz": {"cutoff_hz": 99999.0, "eq3_db": 12.0},
    }
    clean, clamped = validate_and_clamp(bad)
    print(json.dumps({"clean": clean, "clamped": clamped}, indent=2))
