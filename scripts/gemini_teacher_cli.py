"""CLI bridge for Antigravity Gemini Multimodal Audio Teacher Distillation (deep_v7).

Enables Gemini (listening directly to ref_clip.wav and cand_clip.wav via multimodal audio)
to evaluate timbre by ear, prescribe bounded SFZ parameter refinements, render candidates,
and emit high-quality distillation trajectories under `workspace/ai_trainer/trajectories_v7/`.
"""
import argparse
import copy
import glob
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402
import tone_paths  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import stem_cleaner  # noqa: E402
import student_model as sm  # noqa: E402
import teacher_loop as tl  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

DEFAULT_TRAJ_V7 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories_v7")


def _find_cached_cleaned_wav(song, stem):
    """Reuse an already-cleaned stem WAV from prior trajectories if available."""
    slug = tone_paths.song_slug(song)
    for tdir in ("trajectories_v6", "trajectories_v5", "trajectories_v4"):
        pat = os.path.join(_cache_env.WORKSPACE, "ai_trainer", tdir, slug, "*_trajectory.json")
        for tp in glob.glob(pat):
            try:
                d = json.load(open(tp, encoding="utf-8"))
                if d.get("song") == song and d.get("stem") == stem:
                    traj = d.get("trajectory", [])
                    if traj:
                        cw = traj[0].get("cleaned_wav")
                        if cw and os.path.isfile(cw):
                            return cw
            except Exception:
                continue
    return None


def _save_listening_clip(src_wav, out_wav, sr=22050, max_sec=4.5, aligned_start=False):
    """Save a loudness-normalized 16-bit mono WAV clip (<= 4.5s) for Gemini audio listening."""
    if aligned_start:
        y = pe._load_cand_aligned(src_wav, int(round(max_sec * sr)), sr=sr)
    else:
        y = pe._load_active_slice(src_wav, sr=sr, max_sec=max_sec)
    y = pe._normalize_rms(y, target_rms=0.14)
    peak = float(np.max(np.abs(y))) + 1e-12
    if peak > 0.92:
        y = y * (0.92 / peak)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    tc.save_wav16(out_wav, y, sr)
    return os.path.abspath(out_wav)


def _seed_default_cfg(seed_name):
    reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    info = reg[seed_name]
    cfg = copy.deepcopy(vcs.DEFAULT_CONFIG)
    cfg["engine"] = "seed_sfz"
    cfg["seed_instrument"] = seed_name
    cfg["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
    cfg["sfz"]["ampeg_attack"] = info["default_attack"]
    cfg["sfz"]["ampeg_release"] = info["default_release"]
    cfg["sfz"]["lfo_vibrato_cents"] = 0.0
    clean_cfg, _ = vcs.validate_and_clamp(cfg)
    return clean_cfg


def _load_json_arg(val):
    if os.path.isfile(val):
        return json.load(open(val, encoding="utf-8"))
    return json.loads(val)


def _find_prior_best_cfg(song, stem, seed):
    """Reuse best matching-seed SFZ config from trajectories_v6/v5 as fast iter_00 warmstart."""
    slug = tone_paths.song_slug(song)
    best_ls, best_cfg = -1.0, None
    for tdir in ("trajectories_v6", "trajectories_v5"):
        pat = os.path.join(_cache_env.WORKSPACE, "ai_trainer", tdir, slug, "*_trajectory.json")
        for tp in glob.glob(pat):
            try:
                d = json.load(open(tp, encoding="utf-8"))
                if d.get("song") == song and d.get("stem") == stem:
                    w = d["trajectory"][int(d.get("winner_idx", 0))]
                    cfg = w.get("config", {})
                    if cfg.get("engine") == "seed_sfz" and cfg.get("seed_instrument") == seed:
                        ls = float(d.get("best_local_score", 0.0))
                        if ls > best_ls:
                            best_ls = ls
                            best_cfg = copy.deepcopy(cfg)
            except Exception:
                continue
    return best_cfg


def _prepare_one(song, kb, stem, seed, out_dir, no_local_opt=False, warmstart_prior=True):
    t0 = time.perf_counter()
    slug = tone_paths.song_slug(song)
    kb_ascii = tone_paths.ascii_keyboard(vcs._KB_MAP.get(kb, kb))
    is_v8 = ("v8" in os.path.basename(os.path.normpath(out_dir)).lower())
    run_folder = "runs_v8" if is_v8 else "runs_v7"
    run_root = os.path.join(_cache_env.WORKSPACE, "ai_trainer", run_folder, slug, f"{kb_ascii}_{stem}")
    os.makedirs(run_root, exist_ok=True)

    cleaned_wav = _find_cached_cleaned_wav(song, stem)
    if not cleaned_wav:
        stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
        clean_rep = stem_cleaner.clean_stem(
            stem_dir, stem, out_dir=os.path.join(run_root, "cleaned"), song_name=song
        )
        cleaned_wav = clean_rep["cleaned_wav"]

    ref_clip = _save_listening_clip(cleaned_wav, os.path.join(run_root, "ref_clip.wav"), aligned_start=False)
    events = vcs._transcribe_stem_phrase(cleaned_wav, stem, seed, kb_cn=vcs._KB_MAP.get(kb, "右手"))

    prior_cfg = _find_prior_best_cfg(song, stem, seed) if warmstart_prior else None
    init_cfg = prior_cfg if prior_cfg is not None else _seed_default_cfg(seed)
    target_midi = float(np.median([m for _, _, m, _ in events])) if events else 60.0
    opt_before, opt_after = None, None
    if not no_local_opt and prior_cfg is None:
        init_cfg, opt_before, opt_after = tl._local_dsp_optimize(
            song, kb, stem, init_cfg, cleaned_wav, target_midi, run_root, cached_events=events
        )

    iter0_dir = os.path.join(run_root, "iter_00")
    build0 = vcs.compile_and_render(
        song, kb, stem, init_cfg, iter0_dir, cached_clean_wav=cleaned_wav, cached_events=events
    )
    cand0_clip = _save_listening_clip(
        build0["audition_wav"], os.path.join(iter0_dir, "cand_clip.wav"), aligned_start=True
    )
    metrics0 = pe.evaluate_pair(
        cleaned_wav, build0["audition_wav"],
        aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed,
    )

    state = {
        "song": song,
        "slug": slug,
        "keyboard": kb,
        "stem": stem,
        "protocol": "deep_v8_gemini_audio" if is_v8 else "deep_v7_gemini_audio",
        "teacher": "antigravity_gemini_multimodal_audio",
        "run_root": os.path.abspath(run_root),
        "traj_root": os.path.abspath(out_dir),
        "cleaned_wav": os.path.abspath(cleaned_wav),
        "ref_clip_wav": ref_clip,
        "events": events,
        "local_opt_before": opt_before,
        "local_opt_after": opt_after,
        "trajectory": [
            {
                "iter": 0,
                "config": build0["config"],
                "clamped": build0["clamped"],
                "sfz_path": build0["sfz_path"],
                "audition_wav": build0["audition_wav"],
                "cand_clip_wav": cand0_clip,
                "cleaned_wav": os.path.abspath(cleaned_wav),
                "local_metrics": metrics0,
                "render_info": build0["render_info"],
            }
        ],
    }
    state_path = os.path.join(run_root, "state.json")
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    return {
        "state_path": os.path.abspath(state_path),
        "song": song,
        "stem": stem,
        "keyboard": kb,
        "seed": seed,
        "ref_clip_wav": ref_clip,
        "cand_clip_wav": cand0_clip,
        "local_opt": {"before": opt_before, "after": opt_after},
        "sfz": build0["config"]["sfz"],
        "local_metrics": {
            "local_score": metrics0["local_score"],
            "clap_sim": metrics0.get("clap_sim"),
            "ltas_mae_db": metrics0["ltas_mae_db"],
            "band_delta_db": metrics0["band_delta_db"],
            "mfcc_dist": metrics0.get("mfcc_dist"),
            "centroid_ratio": metrics0.get("centroid_ratio"),
            "tilt_delta_db_per_oct": metrics0.get("tilt_delta_db_per_oct"),
            "attack_delta_ms": metrics0.get("attack_delta_ms"),
            "clipping": metrics0["clipping"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def cmd_prepare(args):
    res = _prepare_one(args.song, args.keyboard, args.stem, args.seed, args.out_dir, args.no_local_opt)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def _render_one(state_path, patch):
    t0 = time.perf_counter()
    state = json.load(open(state_path, encoding="utf-8"))

    base_cfg = copy.deepcopy(state["trajectory"][-1]["config"])
    if "seed_instrument" in patch and patch["seed_instrument"] in vcs.ALLOWED_SEEDS - {"none"}:
        base_cfg["seed_instrument"] = patch["seed_instrument"]
    sfz_patch = patch.get("sfz", patch)
    for k, v in sfz_patch.items():
        if k in vcs.PARAM_BOUNDS["sfz"]:
            base_cfg["sfz"][k] = float(v)
    base_cfg["sfz"]["lfo_vibrato_cents"] = 0.0
    base_cfg["engine"] = "seed_sfz"

    next_idx = len(state["trajectory"])
    iter_dir = os.path.join(state["run_root"], f"iter_{next_idx:02d}")
    seed = base_cfg["seed_instrument"]

    prev_seed = state["trajectory"][-1]["config"]["seed_instrument"]
    events = state["events"]
    if seed != prev_seed:
        events = vcs._transcribe_stem_phrase(
            state["cleaned_wav"], state["stem"], seed, kb_cn=vcs._KB_MAP.get(state["keyboard"], "右手")
        )

    build = vcs.compile_and_render(
        state["song"], state["keyboard"], state["stem"], base_cfg, iter_dir,
        cached_clean_wav=state["cleaned_wav"], cached_events=events,
    )
    cand_clip = _save_listening_clip(
        build["audition_wav"], os.path.join(iter_dir, "cand_clip.wav"), aligned_start=True
    )
    metrics = pe.evaluate_pair(
        state["cleaned_wav"], build["audition_wav"],
        aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed,
    )

    entry = {
        "iter": next_idx,
        "config": build["config"],
        "clamped": build["clamped"],
        "sfz_path": build["sfz_path"],
        "audition_wav": build["audition_wav"],
        "cand_clip_wav": cand_clip,
        "cleaned_wav": state["cleaned_wav"],
        "local_metrics": metrics,
        "render_info": build["render_info"],
    }
    state["trajectory"].append(entry)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    prev_m = state["trajectory"][next_idx - 1]["local_metrics"]
    return {
        "state_path": os.path.abspath(state_path),
        "song": state["song"],
        "stem": state["stem"],
        "iter": next_idx,
        "seed": seed,
        "cand_clip_wav": cand_clip,
        "clamped": build["clamped"],
        "sfz": build["config"]["sfz"],
        "local_metrics": {
            "local_score": metrics["local_score"],
            "delta_local_score": round(float(metrics["local_score"]) - float(prev_m["local_score"]), 2),
            "clap_sim": metrics.get("clap_sim"),
            "ltas_mae_db": metrics["ltas_mae_db"],
            "band_delta_db": metrics["band_delta_db"],
            "mfcc_dist": metrics.get("mfcc_dist"),
            "centroid_ratio": metrics.get("centroid_ratio"),
            "tilt_delta_db_per_oct": metrics.get("tilt_delta_db_per_oct"),
            "attack_delta_ms": metrics.get("attack_delta_ms"),
            "clipping": metrics["clipping"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def cmd_render(args):
    patch = _load_json_arg(args.config_json)
    res = _render_one(args.state, patch)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def _finalize_one(state_path, winner_idx, critiques):
    state = json.load(open(state_path, encoding="utf-8"))
    traj = state["trajectory"]

    crit_by_iter = {}
    if isinstance(critiques, list):
        for c in critiques:
            crit_by_iter[int(c["iter"])] = c
    elif isinstance(critiques, dict):
        for k, c in critiques.items():
            crit_by_iter[int(k)] = c

    for entry in traj:
        it = int(entry["iter"])
        c = crit_by_iter.get(it, {})
        ms = float(c.get("match_score", 6.0))
        entry["gemini_critique"] = {
            "match_score": ms,
            "seed_ok": bool(c.get("seed_ok", True)),
            "timbre_notes": c.get("timbre_notes", ""),
            "defects": c.get("defects", []),
            "accepted": bool(c.get("accepted", ms >= 7.0)),
        }
        entry["qwen_critique"] = entry["gemini_critique"]

    w_idx = int(winner_idx)
    if w_idx < 0 or w_idx >= len(traj):
        raise ValueError(f"winner_idx {w_idx} out of range [0, {len(traj)-1}]")
    win = traj[w_idx]
    best_ms = float(win["gemini_critique"]["match_score"])
    best_ls = float(win["local_metrics"]["local_score"])
    best_clap = float(win["local_metrics"].get("clap_sim") or 0.0)
    converged = bool(best_ms >= 7.0 or (best_ms >= 6.5 and (best_ls >= 65.0 or best_clap >= 0.72)))

    out_dir = os.path.join(state["traj_root"], state["slug"])
    os.makedirs(out_dir, exist_ok=True)
    kb_ascii = tone_paths.ascii_keyboard(vcs._KB_MAP.get(state["keyboard"], state["keyboard"]))
    out_path = os.path.join(out_dir, f"{kb_ascii}_{state['stem']}_trajectory.json")

    doc = {
        "song": state["song"],
        "slug": state["slug"],
        "keyboard": state["keyboard"],
        "stem": state["stem"],
        "protocol": state["protocol"],
        "teacher": state["teacher"],
        "winner_idx": w_idx,
        "converged": converged,
        "best_match_score": best_ms,
        "best_local_score": best_ls,
        "best_clap_sim": best_clap,
        "ref_clip_wav": state["ref_clip_wav"],
        "trajectory": traj,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)

    return {
        "saved": os.path.abspath(out_path),
        "song": state["song"],
        "stem": state["stem"],
        "seed": win["config"]["seed_instrument"],
        "winner_idx": w_idx,
        "converged": converged,
        "best_match_score": best_ms,
        "best_local_score": best_ls,
        "best_clap_sim": best_clap,
        "n_iters": len(traj),
    }


def cmd_finalize(args):
    critiques = _load_json_arg(args.critiques_json)
    res = _finalize_one(args.state, args.winner_idx, critiques)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_batch_prepare(args):
    items = _load_json_arg(args.manifest_json)
    results = []
    for i, it in enumerate(items):
        print(f"[{i+1}/{len(items)}] prepare {it['song']}|{it['stem']} ({it['seed']})...", flush=True)
        try:
            r = _prepare_one(it["song"], it["keyboard"], it["stem"], it["seed"], args.out_dir, args.no_local_opt)
            results.append(r)
        except Exception as e:
            results.append({"song": it["song"], "stem": it["stem"], "error": str(e)})
    if args.results_out:
        with open(args.results_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Batch prepare complete: {len(results)} stems -> {args.results_out or 'stdout'}", flush=True)


def cmd_batch_render(args):
    items = _load_json_arg(args.patches_json)
    results = []
    for i, it in enumerate(items):
        print(f"[{i+1}/{len(items)}] render {it['state_path']}...", flush=True)
        try:
            r = _render_one(it["state_path"], it["patch"])
            results.append(r)
        except Exception as e:
            results.append({"state_path": it["state_path"], "error": str(e)})
    if args.results_out:
        with open(args.results_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Batch render complete: {len(results)} stems -> {args.results_out or 'stdout'}", flush=True)


def cmd_batch_finalize(args):
    items = _load_json_arg(args.finalize_json)
    results = []
    for i, it in enumerate(items):
        try:
            r = _finalize_one(it["state_path"], it["winner_idx"], it["critiques"])
            results.append(r)
        except Exception as e:
            results.append({"state_path": it["state_path"], "error": str(e)})
    if args.results_out:
        with open(args.results_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({"finalized": len(results), "results": results}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Antigravity Gemini Multimodal Audio Teacher CLI (deep_v7).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--song", required=True)
    p_prep.add_argument("--keyboard", required=True)
    p_prep.add_argument("--stem", required=True)
    p_prep.add_argument("--seed", required=True)
    p_prep.add_argument("--out-dir", default=DEFAULT_TRAJ_V7)
    p_prep.add_argument("--no-local-opt", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("--state", required=True)
    p_ren.add_argument("--config-json", required=True)
    p_ren.set_defaults(func=cmd_render)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--state", required=True)
    p_fin.add_argument("--winner-idx", type=int, required=True)
    p_fin.add_argument("--critiques-json", required=True)
    p_fin.set_defaults(func=cmd_finalize)

    p_bp = sub.add_parser("batch-prepare")
    p_bp.add_argument("--manifest-json", required=True)
    p_bp.add_argument("--out-dir", default=DEFAULT_TRAJ_V7)
    p_bp.add_argument("--no-local-opt", action="store_true")
    p_bp.add_argument("--results-out", default="")
    p_bp.set_defaults(func=cmd_batch_prepare)

    p_br = sub.add_parser("batch-render")
    p_br.add_argument("--patches-json", required=True)
    p_br.add_argument("--results-out", default="")
    p_br.set_defaults(func=cmd_batch_render)

    p_bf = sub.add_parser("batch-finalize")
    p_bf.add_argument("--finalize-json", required=True)
    p_bf.add_argument("--results-out", default="")
    p_bf.set_defaults(func=cmd_batch_finalize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
