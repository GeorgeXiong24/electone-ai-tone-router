"""Register and verify CC0 multi-sample SFZ seed libraries (inside workspace/libraries/)."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import native_render as nr  # noqa: E402
import real_seed as rs  # noqa: E402

LIB_ROOT = os.path.join(_cache_env.WORKSPACE, "libraries")
REGISTRY_PATH = os.path.join(LIB_ROOT, "seed_registry.json")


def _build_wav_dir_sfz(out_sfz, wav_dir, *, file_prefix="", octave_shift=0,
                       default_cutoff=6500.0, attack=0.003, release=0.35):
    """Build a clean SFZ wrapper pointing to a read-only directory of note WAVs."""
    if not os.path.isdir(wav_dir):
        raise FileNotFoundError(f"Sample directory not found: {wav_dir}")
    notes = {}
    for fname in sorted(os.listdir(wav_dir)):
        if not fname.lower().endswith(".wav"):
            continue
        if file_prefix and not fname.lower().startswith(file_prefix.lower()):
            continue
        m = rs.note_to_midi(fname)
        if m is None:
            continue
        midi = int(m) + int(octave_shift)
        if 0 <= midi <= 127 and midi not in notes:
            notes[midi] = fname
    if not notes:
        raise RuntimeError(f"No note WAVs found in {wav_dir} (prefix={file_prefix!r})")

    keys = sorted(notes)
    dp = wav_dir.replace("\\", "/")
    if not dp.endswith("/"):
        dp += "/"

    lines = [
        "// electone-ai-tone-router : seed SFZ wrapper",
        "<control>",
        f"default_path={dp}",
        "<global>",
        "amp_veltrack=45",
        "fil_type=lpf_2p",
        f"cutoff={default_cutoff:g}",
        "fil_veltrack=1800",
        f"ampeg_attack={attack:g}",
        f"ampeg_release={release:g}",
        "<group>",
    ]
    for i, k in enumerate(keys):
        lokey = 0 if i == 0 else (keys[i - 1] + k) // 2 + 1
        hikey = 127 if i == len(keys) - 1 else (k + keys[i + 1]) // 2
        lines.append(
            f"<region> sample={notes[k]} pitch_keycenter={k} "
            f"lokey={lokey} hikey={hikey}"
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_sfz)), exist_ok=True)
    with open(out_sfz, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_sfz


def build_registry():
    os.makedirs(LIB_ROOT, exist_ok=True)

    # Generate wrappers for read-only D:\SampleLibraries\guitar_alt & bass_seed
    guitar_sfz = _build_wav_dir_sfz(
        os.path.join(LIB_ROOT, "karoryfer_guitar.sfz"),
        r"D:\SampleLibraries\guitar_alt",
        file_prefix="black_mf_",
        octave_shift=-12,
        default_cutoff=6500.0,
        attack=0.002,
        release=0.35,
    )
    bass_sfz = _build_wav_dir_sfz(
        os.path.join(LIB_ROOT, "karoryfer_bass.sfz"),
        r"D:\SampleLibraries\bass_seed",
        file_prefix="",
        octave_shift=12,
        default_cutoff=3500.0,
        attack=0.003,
        release=0.30,
    )

    salamander_sfz = r"D:\SampleLibraries\AccurateSalamanderGrandPianoV6.2e_48khz24bit\sfz_live\Accurate-SalamanderGrandPiano_flat.Recommended.sfz"
    rhodes_sfz = os.path.join(LIB_ROOT, "jrhodes3d", "jRhodes3d-st.sfz")
    violin_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "SViolinVib.sfz")
    strings_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "StringsSectionFull.sfz")
    flute_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "FluteSusVib.sfz")
    sax_sfz = os.path.join(LIB_ROOT, "vcsl", "Aerophones", "Reed Aerophones", "Tenor Saxophone - Vibrato.sfz")
    eguitar_sfz = os.path.join(LIB_ROOT, "freepats_eguitar", "EGuitarFSBS-clean bridge 20260807.sfz")
    trumpet_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "TrumpetSusVib.sfz")
    organ_sfz = os.path.join(LIB_ROOT, "vsco2-ce", "OrganQuiet.sfz")

    registry = {
        "piano": {
            "sfz_path": os.path.abspath(salamander_sfz),
            "default_cutoff_hz": 12000.0,
            "min_cutoff_hz": 2200.0,
            "default_attack": 0.002,
            "default_release": 0.45,
            "volume_db": 0.0,
            "sustained": False,
        },
        "electric_piano": {
            "sfz_path": os.path.abspath(rhodes_sfz),
            "default_cutoff_hz": 9000.0,
            "min_cutoff_hz": 2200.0,
            "default_attack": 0.002,
            "default_release": 0.40,
            "volume_db": -6.0,
            "sustained": False,
        },
        "acoustic_guitar": {
            "sfz_path": os.path.abspath(guitar_sfz),
            "default_cutoff_hz": 6500.0,
            "min_cutoff_hz": 2200.0,
            "default_attack": 0.002,
            "default_release": 0.35,
            "volume_db": 14.0,
            "sustained": False,
        },
        "bass": {
            "sfz_path": os.path.abspath(bass_sfz),
            "default_cutoff_hz": 3500.0,
            "min_cutoff_hz": 1200.0,
            "default_attack": 0.003,
            "default_release": 0.30,
            "volume_db": 8.0,
            "sustained": False,
        },
        "violin": {
            "sfz_path": os.path.abspath(violin_sfz),
            "default_cutoff_hz": 14000.0,
            "min_cutoff_hz": 6500.0,
            "default_attack": 0.015,
            "default_release": 0.40,
            "volume_db": 14.0,
            "sustained": True,
        },
        "strings_ensemble": {
            "sfz_path": os.path.abspath(strings_sfz),
            "default_cutoff_hz": 13000.0,
            "min_cutoff_hz": 4500.0,
            "default_attack": 0.035,
            "default_release": 0.55,
            "volume_db": 6.0,
            "sustained": True,
        },
        "flute": {
            "sfz_path": os.path.abspath(flute_sfz),
            "default_cutoff_hz": 8500.0,
            "min_cutoff_hz": 1800.0,
            "default_attack": 0.030,
            "default_release": 0.45,
            "volume_db": 15.0,
            "sustained": True,
        },
        "saxophone": {
            "sfz_path": os.path.abspath(sax_sfz),
            "default_cutoff_hz": 7500.0,
            "min_cutoff_hz": 1800.0,
            "default_attack": 0.020,
            "default_release": 0.40,
            "volume_db": 6.0,
            "sustained": True,
        },
        "electric_guitar": {
            "sfz_path": os.path.abspath(eguitar_sfz),
            "default_cutoff_hz": 7000.0,
            "min_cutoff_hz": 2400.0,
            "default_attack": 0.002,
            "default_release": 0.35,
            "volume_db": 0.0,
            "sustained": False,
        },
        "trumpet": {
            "sfz_path": os.path.abspath(trumpet_sfz),
            "default_cutoff_hz": 11000.0,
            "min_cutoff_hz": 3500.0,
            "default_attack": 0.015,
            "default_release": 0.35,
            "volume_db": 12.0,
            "sustained": True,
        },
        "organ": {
            "sfz_path": os.path.abspath(organ_sfz),
            "default_cutoff_hz": 9000.0,
            "min_cutoff_hz": 2400.0,
            "default_attack": 0.010,
            "default_release": 0.30,
            "volume_db": 11.0,
            "sustained": True,
        },
    }

    for k, v in registry.items():
        if not os.path.isfile(v["sfz_path"]):
            raise FileNotFoundError(f"Missing SFZ for {k}: {v['sfz_path']}")

    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    return registry


def verify_registry(registry):
    import voice_config_schema as vcs
    smoke_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "smoke", "seeds")
    os.makedirs(smoke_dir, exist_ok=True)
    results = {}
    for name, info in registry.items():
        if name == "bass":
            events = [(0.0, 1.0, 36, 0.90), (0.0, 1.0, 43, 0.85), (1.1, 1.0, 33, 0.92)]
        elif info["sustained"] and name not in ("strings_ensemble", "organ"):
            events = [(0.0, 1.0, 67, 0.90), (0.0, 1.0, 72, 0.85), (1.1, 1.0, 76, 0.92)]
        else:
            # 4-note polyphonic chord test to catch polyphonic headroom clipping
            events = [
                (0.0, 1.2, 48, 0.90), (0.0, 1.2, 60, 0.88),
                (0.0, 1.2, 64, 0.88), (0.0, 1.2, 67, 0.88),
                (1.3, 1.2, 53, 0.90), (1.3, 1.2, 60, 0.88),
                (1.3, 1.2, 65, 0.88), (1.3, 1.2, 69, 0.88),
            ]
        cfg = dict(vcs.DEFAULT_CONFIG["sfz"])
        cfg["cutoff_hz"] = info["default_cutoff_hz"]
        cfg["ampeg_attack"] = info["default_attack"]
        cfg["ampeg_release"] = info["default_release"]
        sfz_wrapped = os.path.join(smoke_dir, f"seed_{name}.sfz")
        vcs._write_seed_sfz_from_cfg(
            sfz_wrapped, info["sfz_path"], cfg, "right",
            volume_db=float(info.get("volume_db", 0.0)),
        )
        out_wav = os.path.join(smoke_dir, f"seed_{name}.wav")
        r = nr.render_sfz(sfz_wrapped, events, out_wav, sr=44100)
        results[name] = r
        print(f"  [{name:18s}] renderer={r['renderer']} peak={r['peak_dbfs']:6.2f} dBFS rms={r['rms_dbfs']:6.2f} dBFS")
        if r["peak_dbfs"] < -38.0:
            raise RuntimeError(f"Seed {name} rendered near-silent: {r}")
        if r["peak_dbfs"] >= -0.5:
            raise RuntimeError(f"Seed {name} clipped on polyphonic chord (peak={r['peak_dbfs']} dBFS): lower volume_db!")
    return results


if __name__ == "__main__":
    reg = build_registry()
    print(f"Wrote {REGISTRY_PATH} ({len(reg)} instruments)")
    verify_registry(reg)
