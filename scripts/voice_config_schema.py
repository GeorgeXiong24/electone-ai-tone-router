"""Bounded VoiceConfig schema, validator/clamper, and deterministic SFZ compiler (Phase 1.0)."""
import copy
import json
import os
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
        "fil_veltrack": (0.0, 3600.0),
        "amp_veltrack": (10.0, 100.0),
        "ampeg_attack": (0.001, 0.08),
        "ampeg_release": (0.08, 1.2),
        "resonance": (0.0, 6.0),
        "eq1_db": (-6.0, 6.0),
        "eq2_db": (-6.0, 6.0),
        "eq3_db": (-6.0, 6.0),
    },
}

DEFAULT_CONFIG = {
    "engine": "anchor_sfz",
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
        "fil_veltrack": 1800.0,
        "amp_veltrack": 45.0,
        "ampeg_attack": 0.003,
        "ampeg_release": 0.30,
        "resonance": 0.5,
        "eq1_db": 0.0,
        "eq2_db": 0.0,
        "eq3_db": 0.0,
    },
}

ALLOWED_ENGINES = {"anchor_sfz", "vital_wavetable", "piano_seed"}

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
    return out, clamped


def _write_sfz_from_cfg(sfz_path, samples, sfz_cfg, keyboard):
    """Write SFZ 2.0 instrument with bounded <global> opcodes and full-span outer regions."""
    lines = [
        "// electone-ai-tone-router : AI-planned SFZ instrument",
        f"// keyboard={keyboard}  keys={min(samples)}..{max(samples)}",
        "<global>",
        f"amp_veltrack={sfz_cfg['amp_veltrack']:g}",
        "fil_type=lpf_2p",
        f"cutoff={sfz_cfg['cutoff_hz']:g}",
        f"fil_veltrack={sfz_cfg['fil_veltrack']:g}",
        f"resonance={sfz_cfg['resonance']:g}",
        f"ampeg_attack={sfz_cfg['ampeg_attack']:g}",
        f"ampeg_release={sfz_cfg['ampeg_release']:g}",
        f"eq1_freq=110 eq1_bw=1.0 eq1_gain={sfz_cfg['eq1_db']:.2f}",
        f"eq2_freq=750 eq2_bw=1.0 eq2_gain={sfz_cfg['eq2_db']:.2f}",
        f"eq3_freq=4000 eq3_bw=1.0 eq3_gain={sfz_cfg['eq3_db']:.2f}",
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


def _phrase_for_keyboard(kb_cn):
    if kb_cn == "右手":
        return bst.upper_phrase()
    if kb_cn == "左手":
        return [(s, d, m + bst.CFG["lower_transpose"], v)
                for (s, d, m, v) in bst.lower_phrase()]
    return bst.pedal_phrase()


def compile_and_render(song, keyboard, stem, cfg, iter_dir,
                       cached_clean_wav=None, cached_anchors=None):
    """Clean stem -> extract/filter anchors -> resynthesize WAVs -> write SFZ -> render 1:1."""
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
