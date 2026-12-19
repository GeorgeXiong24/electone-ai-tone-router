"""Batch-separate downloaded v8_*.wav tracks via BS-RoFormer (GPU single-load) and register verified stems."""
import glob
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import clap_scorer as cs  # noqa: E402
import infer_student as ist  # noqa: E402

ROOT = _cache_env.ROOT
WS = _cache_env.WORKSPACE
AUDIO_DIR = os.path.join(WS, "audio")
STEMS_ROOT = os.path.join(WS, "stems")
MANIFEST_PATH = os.path.join(WS, "ai_trainer", "verified_stem_seeds.json")
V8_TRACKS_MANIFEST = os.path.join(WS, "ai_trainer", "v8_tracks_manifest.json")
MODEL_NAME = "roformer-model-bs-roformer-sw-by-jarredou"


def separate_batch(songs_to_sep):
    if not songs_to_sep:
        print("All v8 songs already separated.", flush=True)
        return
    staging = os.path.join(STEMS_ROOT, ".staging", "v8_batch")
    out_raw = os.path.join(STEMS_ROOT, ".staging", "v8_batch_out")
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    if os.path.isdir(out_raw):
        shutil.rmtree(out_raw, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    os.makedirs(out_raw, exist_ok=True)

    for song in songs_to_sep:
        src = os.path.join(AUDIO_DIR, f"{song}.wav")
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(staging, f"{song}.wav"))

    infer_exe = os.path.join(ROOT, ".venv", "Scripts", "bs-roformer-infer.exe")
    model_dir = os.path.join(WS, "models")
    ckpt_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*.ckpt"))
    cfg_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*aligned*.yaml"))
    if not cfg_list:
        cfg_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*.yaml"))

    env = os.environ.copy()
    env["PATH"] = os.path.join(ROOT, "tools") + ";" + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if ckpt_list and cfg_list:
        cmd = [
            infer_exe,
            "--input_folder", staging,
            "--store_dir", out_raw,
            "--model_path", ckpt_list[0],
            "--config_path", cfg_list[0],
            "--device", "cuda",
            "--output_format", "wav_float32",
        ]
    else:
        cmd = [
            infer_exe,
            "--input_folder", staging,
            "--store_dir", out_raw,
            "--models_dir", model_dir,
            "--model", MODEL_NAME,
            "--device", "cuda",
            "--output_format", "wav_float32",
        ]

    print(f"Running GPU BS-RoFormer batch separation on {len(songs_to_sep)} tracks...", flush=True)
    res = subprocess.run(cmd, env=env, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"bs-roformer-infer failed with exit code {res.returncode}")

    # Organize outputs into workspace/stems/<song>/<stem>.wav
    # bs-roformer-infer writes either <out_raw>/<song>_<stem>.wav or <out_raw>/<song>/<stem>.wav
    for song in songs_to_sep:
        dst_dir = os.path.join(STEMS_ROOT, song)
        os.makedirs(dst_dir, exist_ok=True)
        sub = os.path.join(out_raw, song)
        if os.path.isdir(sub):
            for fn in os.listdir(sub):
                if fn.lower().endswith((".wav", ".flac")):
                    shutil.move(os.path.join(sub, fn), os.path.join(dst_dir, fn))
        else:
            for fn in os.listdir(out_raw):
                if fn.startswith(f"{song}_") and fn.lower().endswith((".wav", ".flac")):
                    stem_name = fn[len(song) + 1:]
                    shutil.move(os.path.join(out_raw, fn), os.path.join(dst_dir, stem_name))

    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(out_raw, ignore_errors=True)


def register_verified_stems():
    v8_tracks = json.load(open(V8_TRACKS_MANIFEST, encoding="utf-8"))
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    cs._get_clap()

    chosen_jobs = []
    for rec in v8_tracks:
        song = rec["song"]
        seed = rec["target_seed"]
        sdir = os.path.join(STEMS_ROOT, song)
        if not os.path.isdir(sdir):
            continue
        # Pick the strongest active instrument stem (piano/guitar/other) that matches target_seed
        cands = []
        for st in ("other", "piano", "guitar"):
            p = ist._find_stem(sdir, st)
            if not p:
                continue
            rms, loud = ist._stem_activity(p)
            if rms > -32.0 and loud >= 10.0:
                probs = cs.clap_classify_seed(p, list(cs._SEED_PROMPTS.keys()))
                cands.append((rms + 6.0 * probs.get(seed, 0.0), rms, loud, st, probs.get(seed, 0.0)))
        if not cands:
            continue
        cands.sort(reverse=True)
        _, best_rms, best_loud, best_stem, best_prob = cands[0]
        # Register primary stem as verified, and quieter residual stems as bleed_exclude
        key = f"{song}|{best_stem}"
        manifest[key] = {
            "status": "verified",
            "seed": seed,
            "note": f"v8 CLAP-verified ({best_prob:.2f}, rms={best_rms:.1f}dB)",
        }
        kb = "left" if best_stem == "guitar" else "right"
        chosen_jobs.append({"song": song, "stem": best_stem, "keyboard": kb, "seed": seed})
        for _, r2, l2, st2, _ in cands[1:]:
            if best_rms - r2 >= 3.0:
                manifest[f"{song}|{st2}"] = {
                    "status": "bleed_exclude",
                    "seed": None,
                    "note": f"v8 secondary bleed of {best_stem}",
                }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    jobs_out = os.path.join(WS, "ai_trainer", "v8_distill_jobs.json")
    # Also append newly unlocked existing songs (p13b_01_trumpet_jazz|other, p13b_05_organ_pipe|guitar)
    existing_unlocks = [
        {"song": "p13b_01_trumpet_jazz", "stem": "other", "keyboard": "right", "seed": "trumpet"},
        {"song": "p13b_05_organ_pipe", "stem": "guitar", "keyboard": "left", "seed": "organ"},
    ]
    all_jobs = existing_unlocks + chosen_jobs
    with open(jobs_out, "w", encoding="utf-8") as f:
        json.dump(all_jobs, f, ensure_ascii=False, indent=2)
    print(f"Registered {len(chosen_jobs)} v8 stems + 2 unlocked stems = {len(all_jobs)} distill jobs -> {jobs_out}", flush=True)


def main():
    v8_tracks = json.load(open(V8_TRACKS_MANIFEST, encoding="utf-8"))
    songs_to_sep = []
    for rec in v8_tracks:
        song = rec["song"]
        sdir = os.path.join(STEMS_ROOT, song)
        has_stems = os.path.isdir(sdir) and any(
            ist._find_stem(sdir, st) is not None for st in ("piano", "guitar", "other", "bass")
        )
        if not has_stems:
            songs_to_sep.append(song)
    separate_batch(songs_to_sep)
    register_verified_stems()


if __name__ == "__main__":
    main()
