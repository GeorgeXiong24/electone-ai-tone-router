"""Collect Student-initiated real-song teacher trajectories for Phase 1.3 distillation."""
import argparse
import concurrent.futures
import glob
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
TRAJ_ROOT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories_v5")
DEFAULT_MANIFEST = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "verified_stem_seeds.json")


def _default_ckpt():
    return CKPT_13 if os.path.isfile(CKPT_13) else CKPT_12


def _has_deep_trajectory(song, kb, stem, traj_root, protocol_tag="deep_v5"):
    slug = tone_paths.song_slug(song)
    kb_ascii = tone_paths.ascii_keyboard(tl.vcs._KB_MAP.get(kb, kb))
    p = os.path.join(traj_root, slug, f"{kb_ascii}_{stem}_trajectory.json")
    if not os.path.isfile(p):
        return False
    try:
        d = json.load(open(p, encoding="utf-8"))
        return d.get("protocol") == protocol_tag
    except Exception:
        return False


def _predict_student_cfg(model, feat_mean, feat_std, seed_vocab, device, wav_path, kb, stem, force_seed=None):
    feat = af.extract_features(wav_path, sr=22050)
    x_norm = (feat - feat_mean) / feat_std
    x_in = np.concatenate([x_norm, sm.KB_TO_OH[kb]]).astype(np.float32)
    with torch.no_grad():
        s_log, p_pred = model(torch.from_numpy(x_in).unsqueeze(0).to(device))
        probs = torch.softmax(s_log, dim=1).squeeze(0).cpu().numpy()
        p_vec = p_pred.squeeze(0).cpu().numpy()
    allowed = set(sm.allowed_seeds_for_stem(stem))
    student_probs = {seed_vocab[i]: float(probs[i]) for i in range(len(seed_vocab)) if seed_vocab[i] in allowed}
    best_idx = max(range(len(seed_vocab)), key=lambda i: float(probs[i]) if seed_vocab[i] in allowed else -1.0)
    pred_seed = force_seed or seed_vocab[best_idx]
    cfg = sm.decode_params(p_vec, pred_seed)
    return pred_seed, cfg, student_probs


def _summarize_collection(traj_root, protocol_tag="deep_v5"):
    files = sorted(glob.glob(os.path.join(traj_root, "*", "*_trajectory.json")))
    docs = []
    for fp in files:
        try:
            d = json.load(open(fp, encoding="utf-8"))
            if d.get("protocol") == protocol_tag:
                docs.append(d)
        except Exception:
            continue

    n = len(docs)
    if n == 0:
        summary = {"total_stems": 0}
    else:
        conv = sum(1 for d in docs if d.get("converged"))
        switches = sum(1 for d in docs if d.get("seed_switched"))
        q_calls = sum(int(d.get("api_usage", {}).get("qwen_calls", 0)) for d in docs)
        ds_calls = sum(int(d.get("api_usage", {}).get("deepseek_calls", 0)) for d in docs)
        tot_tok = sum(int(d.get("api_usage", {}).get("total_tokens", 0)) for d in docs)
        summary = {
            "total_stems": n,
            "converged_count": conv,
            "convergence_rate_pct": round(100.0 * conv / n, 1),
            "mean_iter0_match_score": round(float(np.mean([d.get("iter0_match_score", 0.0) for d in docs])), 2),
            "mean_best_match_score": round(float(np.mean([d.get("best_match_score", 0.0) for d in docs])), 2),
            "mean_iter0_local_score": round(float(np.mean([d.get("iter0_local_score", 0.0) for d in docs])), 2),
            "mean_best_local_score": round(float(np.mean([d.get("best_local_score", 0.0) for d in docs])), 2),
            "seed_switches_count": switches,
            "total_qwen_calls": q_calls,
            "total_deepseek_calls": ds_calls,
            "total_tokens": tot_tok,
        }
    out_path = os.path.join(traj_root, "_collection_summary.json")
    os.makedirs(traj_root, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, out_path


def main(max_new=100, max_per_song=4, max_iters=3, accept_score=6.5,
         workers=2, ckpt_path=None, traj_root=None, only_hardest=0,
         use_tournament=False, songs_filter=None, source_traj_root=None,
         protocol_tag="deep_v5", use_local_opt=True, manifest_path=DEFAULT_MANIFEST):
    traj_root = traj_root or TRAJ_ROOT
    src_traj_root = source_traj_root or TRAJ_ROOT
    manifest = json.load(open(manifest_path, encoding="utf-8")) if (manifest_path and os.path.isfile(manifest_path)) else {}
    ckpt_path = ckpt_path or _default_ckpt()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_mean, feat_std = ckpt["feat_mean"], ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]
    hidden = int(ckpt.get("hidden", 384))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.VoiceConfigStudent(
        in_dim=87, n_seeds=len(seed_vocab), n_params=len(ckpt["param_names"]), hidden=hidden
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Using student checkpoint: {os.path.basename(ckpt_path)} (protocol={protocol_tag}, local_opt={use_local_opt}, manifest={len(manifest)} entries)", flush=True)

    stems_root = os.path.join(_cache_env.WORKSPACE, "stems")
    kb_map = {"bass": "pedal", "guitar": "left", "piano": "right", "other": "right"}
    candidates = []

    if only_hardest and only_hardest > 0:
        existing = []
        for fp in sorted(glob.glob(os.path.join(src_traj_root, "*", "*_trajectory.json"))):
            try:
                d = json.load(open(fp, encoding="utf-8"))
                if d.get("protocol") not in ("deep_v4", "deep_v5"):
                    continue
                existing.append((
                    1 if d.get("converged") else 0,
                    float(d.get("best_match_score", 0.0)),
                    float(d.get("best_local_score", 0.0)),
                    d["song"],
                    d["keyboard"],
                    d["stem"],
                ))
            except Exception:
                continue
        existing.sort()
        seen = set()
        forced_items = []
        if songs_filter:
            for item in existing:
                if item[3] in songs_filter:
                    forced_items.append(item)
        ordered = forced_items + [it for it in existing if it not in forced_items]
        for _conv, _ms, _ls, song, kb, stem in ordered:
            if len(candidates) >= only_hardest:
                break
            if (song, kb, stem) in seen:
                continue
            seen.add((song, kb, stem))
            m_entry = manifest.get(f"{song}|{stem}", {})
            if m_entry.get("status") == "bleed_exclude":
                continue
            if _has_deep_trajectory(song, kb, stem, traj_root, protocol_tag=protocol_tag):
                continue
            sdir = os.path.join(stems_root, song)
            p = infs._find_stem(sdir, stem)
            if not p:
                continue
            rms_db, _ = infs._stem_activity(p)
            v_seed = m_entry.get("seed") if m_entry.get("status") == "verified" else None
            force = v_seed or ("bass" if stem == "bass" else None)
            pred_seed, stu_cfg, stu_probs = _predict_student_cfg(
                model, feat_mean, feat_std, seed_vocab, device, p, kb, stem, force_seed=force
            )
            candidates.append((song, kb, stem, rms_db, pred_seed, stu_cfg, v_seed, stu_probs))
    else:
        songs = sorted(
            [s for s in os.listdir(stems_root) if os.path.isdir(os.path.join(stems_root, s)) and not s.startswith(".")],
            key=lambda s: (0 if s.startswith("p13b_") else 1, s),
        )
        if songs_filter:
            songs = [s for s in songs if s in songs_filter]
        for song in songs:
            sdir = os.path.join(stems_root, song)
            per_song = []
            for stem in ("guitar", "piano", "other", "bass"):
                m_entry = manifest.get(f"{song}|{stem}", {})
                if m_entry.get("status") == "bleed_exclude":
                    continue
                p = infs._find_stem(sdir, stem)
                if not p:
                    continue
                rms_db, loud_pct = infs._stem_activity(p)
                if rms_db <= -32.0 or loud_pct < 10.0:
                    continue
                kb = kb_map[stem]
                if _has_deep_trajectory(song, kb, stem, traj_root, protocol_tag=protocol_tag):
                    continue
                per_song.append((rms_db, song, kb, stem, p, m_entry))
            per_song.sort(reverse=True)
            for item in per_song[:max_per_song]:
                rms_db, song, kb, stem, p, m_entry = item
                v_seed = m_entry.get("seed") if m_entry.get("status") == "verified" else None
                force = v_seed or ("bass" if stem == "bass" else None)
                pred_seed, stu_cfg, stu_probs = _predict_student_cfg(
                    model, feat_mean, feat_std, seed_vocab, device, p, kb, stem, force_seed=force
                )
                candidates.append((song, kb, stem, rms_db, pred_seed, stu_cfg, v_seed, stu_probs))

    targets = candidates[:max_new]
    print(f"Prepared {len(targets)} targets (total available={len(candidates)}, workers={workers}, max_iters={max_iters}, accept_score={accept_score})", flush=True)

    # Pre-warm CLAP on main thread before ThreadPoolExecutor
    try:
        import clap_scorer as cs
        cs._get_clap()
    except Exception:
        pass

    def run_one(idx_item):
        idx, (song, kb, stem, rms_db, pred_seed, stu_cfg, v_seed, stu_probs) = idx_item
        print(f"\n=== [{idx + 1}/{len(targets)}] {song} | {kb} | {stem} (rms={rms_db}) -> seed={pred_seed} (verified={v_seed}) ===", flush=True)
        try:
            tl.run_teacher_loop(
                song, kb, stem,
                max_iters=max_iters,
                apply=False,
                initial_engine="seed_sfz",
                initial_seed=pred_seed,
                initial_cfg=stu_cfg,
                until_accepted=True,
                accept_score=accept_score,
                allow_seed_switch=(v_seed is None),
                traj_root=traj_root,
                use_tournament=use_tournament,
                protocol_tag=protocol_tag,
                verified_seed=v_seed,
                use_local_opt=use_local_opt,
                student_probs=stu_probs,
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

    print(f"\nCollected {done}/{len(targets)} new deep trajectories.", flush=True)
    summary, sum_path = _summarize_collection(traj_root, protocol_tag=protocol_tag)
    print(f"Collection summary saved to {sum_path}:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect Student-initiated real-song teacher trajectories.")
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--max-per-song", type=int, default=4)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--accept-score", type=float, default=6.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--traj-root", default=None)
    ap.add_argument("--source-traj-root", default=None)
    ap.add_argument("--only-hardest", type=int, default=0)
    ap.add_argument("--use-tournament", action="store_true")
    ap.add_argument("--protocol", default="deep_v5")
    ap.add_argument("--no-local-opt", action="store_true")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--songs", default=None, help="Comma-separated song names filter")
    args = ap.parse_args()
    songs_filter = [s.strip() for s in args.songs.split(",") if s.strip()] if args.songs else None
    main(
        max_new=args.max_new,
        max_per_song=args.max_per_song,
        max_iters=args.max_iters,
        accept_score=args.accept_score,
        workers=args.workers,
        ckpt_path=args.checkpoint,
        traj_root=args.traj_root,
        only_hardest=args.only_hardest,
        use_tournament=args.use_tournament,
        songs_filter=songs_filter,
        source_traj_root=args.source_traj_root,
        protocol_tag=args.protocol,
        use_local_opt=(not args.no_local_opt),
        manifest_path=args.manifest,
    )
