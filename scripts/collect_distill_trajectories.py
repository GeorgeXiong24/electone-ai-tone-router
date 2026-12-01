"""Collect Student-initiated real-song teacher trajectories for Phase 1.3 distillation."""
import argparse
import concurrent.futures
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_paths  # noqa: E402
import audio_features as af  # noqa: E402
import infer_student as infs  # noqa: E402
import student_model as sm  # noqa: E402
import teacher_loop as tl  # noqa: E402

CKPT_13 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase13.pt")
CKPT_12 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase12.pt")
TRAJ_ROOT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories")


def _default_ckpt():
    return CKPT_13 if os.path.isfile(CKPT_13) else CKPT_12


def _has_seed_trajectory(song, kb, stem):
    slug = tone_paths.song_slug(song)
    kb_ascii = tone_paths.ascii_keyboard(tl.vcs._KB_MAP.get(kb, kb))
    p = os.path.join(TRAJ_ROOT, slug, f"{kb_ascii}_{stem}_trajectory.json")
    if not os.path.isfile(p):
        return False
    try:
        d = json.load(open(p, encoding="utf-8"))
        traj = d.get("trajectory", [])
        return len(traj) >= 2 and traj[0].get("config", {}).get("engine") == "seed_sfz"
    except Exception:
        return False


def _predict_student_cfg(model, feat_mean, feat_std, seed_vocab, device, wav_path, kb, force_seed=None):
    feat = af.extract_features(wav_path, sr=22050)
    x_norm = (feat - feat_mean) / feat_std
    x_in = np.concatenate([x_norm, sm.KB_TO_OH[kb]]).astype(np.float32)
    with torch.no_grad():
        s_log, p_pred = model(torch.from_numpy(x_in).unsqueeze(0).to(device))
        idx = int(s_log.argmax(dim=1).item())
        p_vec = p_pred.squeeze(0).cpu().numpy()
    pred_seed = force_seed or seed_vocab[idx]
    cfg = sm.decode_params(p_vec, pred_seed)
    return pred_seed, cfg


def main(max_new=28, max_iters=2, workers=3, ckpt_path=None):
    ckpt_path = ckpt_path or _default_ckpt()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_mean, feat_std = ckpt["feat_mean"], ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.VoiceConfigStudent(in_dim=87, n_seeds=len(seed_vocab), n_params=len(ckpt["param_names"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Using student checkpoint: {os.path.basename(ckpt_path)}", flush=True)

    stems_root = os.path.join(_cache_env.WORKSPACE, "stems")
    kb_map = {"bass": "pedal", "guitar": "left", "piano": "right", "other": "right"}

    # Collect up to 2 distinct stems per song (e.g. main + secondary/bass), prioritizing p13b_* first
    songs = sorted(
        [s for s in os.listdir(stems_root) if os.path.isdir(os.path.join(stems_root, s)) and not s.startswith(".")],
        key=lambda s: (0 if s.startswith("p13b_") else 1, s),
    )

    candidates = []
    for song in songs:
        sdir = os.path.join(stems_root, song)
        per_song = []
        for stem in ("guitar", "piano", "other", "bass"):
            p = infs._find_stem(sdir, stem)
            if not p:
                continue
            rms_db, loud_pct = infs._stem_activity(p)
            if rms_db <= -32.0 or loud_pct < 10.0:
                continue
            kb = kb_map[stem]
            if _has_seed_trajectory(song, kb, stem):
                continue
            per_song.append((rms_db, song, kb, stem, p))
        per_song.sort(reverse=True)  # loudest active stems first
        for item in per_song[:2]:
            rms_db, song, kb, stem, p = item
            force = "bass" if stem == "bass" else None
            pred_seed, stu_cfg = _predict_student_cfg(
                model, feat_mean, feat_std, seed_vocab, device, p, kb, force_seed=force
            )
            candidates.append((song, kb, stem, rms_db, pred_seed, stu_cfg))

    targets = candidates[:max_new]
    print(f"Prepared {len(targets)} Student-initiated targets (total available={len(candidates)}, workers={workers})", flush=True)

    def run_one(idx_item):
        idx, (song, kb, stem, rms_db, pred_seed, stu_cfg) = idx_item
        print(f"\n=== [{idx + 1}/{len(targets)}] {song} | {kb} | {stem} (rms={rms_db}) -> student_seed={pred_seed} ===", flush=True)
        try:
            tl.run_teacher_loop(
                song, kb, stem,
                max_iters=max_iters,
                apply=False,
                initial_engine="seed_sfz",
                initial_seed=pred_seed,
                initial_cfg=stu_cfg,
            )
            return True
        except Exception as e:
            print(f"[ERROR] {song} | {kb} | {stem}: {e}", flush=True)
            return False

    done = 0
    if workers <= 1:
        for item in enumerate(targets):
            if run_one(item):
                done += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for ok in ex.map(run_one, enumerate(targets)):
                if ok:
                    done += 1

    print(f"\nCollected {done}/{len(targets)} new Student-initiated seed_sfz trajectories.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect Student-initiated real-song teacher trajectories.")
    ap.add_argument("--max-new", type=int, default=28)
    ap.add_argument("--max-iters", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()
    main(max_new=args.max_new, max_iters=args.max_iters, workers=args.workers, ckpt_path=args.checkpoint)
