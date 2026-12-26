"""Zero-API-cost local DSP + CLAP distillation for uncovered verified stems (deep_v9).

Generates clean `trajectories_v9` entries (with init + analytical + Powell candidates
for preference-pair harvesting) strictly for verified stems lacking an accepted trajectory.
"""
import copy
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import stem_cleaner  # noqa: E402
import teacher_loop as tl  # noqa: E402
import tone_paths  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

MANIFEST_PATH = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "verified_stem_seeds.json")
TRAJ_V9_ROOT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories_v9")
RUNS_V9_ROOT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "runs_v9")

# Uncovered verified stems + 3 clean unmanifested stems verified via multi-prompt CLAP
TARGETS = [
    ("p13b_07_guitar_steel", "pedal", "bass", "bass", False),
    ("p13b_07_guitar_steel", "right", "other", "acoustic_guitar", False),
    ("phase13_04_piano_jazz", "pedal", "bass", "bass", False),
    ("phase13_06_ep_fender", "pedal", "bass", "bass", False),
    ("pilot_07_electric_piano", "pedal", "bass", "bass", False),
    ("p13b_14_pan_flute", "right", "other", "flute", True),
    ("v8_violin_02", "right", "other", "violin", True),
    ("phase13_05_ep_rhodes", "right", "piano", "electric_piano", True),
]


def _seed_default_cfg(seed_name, registry):
    info = registry[seed_name]
    cfg = copy.deepcopy(vcs.DEFAULT_CONFIG)
    cfg["engine"] = "seed_sfz"
    cfg["seed_instrument"] = seed_name
    cfg["sfz"]["cutoff_hz"] = float(info["default_cutoff_hz"])
    cfg["sfz"]["ampeg_attack"] = float(info["default_attack"])
    cfg["sfz"]["ampeg_release"] = float(info["default_release"])
    cfg["sfz"]["lfo_vibrato_cents"] = 0.0
    clean_cfg, _ = vcs.validate_and_clamp(cfg)
    return clean_cfg


def main():
    t0 = time.perf_counter()
    registry = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    os.makedirs(TRAJ_V9_ROOT, exist_ok=True)
    os.makedirs(RUNS_V9_ROOT, exist_ok=True)

    manifest_updated = False
    summary_rows = []
    for song, kb, stem, seed, register_if_good in TARGETS:
        stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
        if not os.path.isdir(stem_dir):
            print(f"[skip] missing stem_dir for {song}", flush=True)
            continue
        slug = tone_paths.song_slug(song)
        kb_ascii = tone_paths.ascii_keyboard(vcs._KB_MAP.get(kb, kb))
        run_root = os.path.join(RUNS_V9_ROOT, slug, f"{kb_ascii}_{stem}")
        os.makedirs(run_root, exist_ok=True)

        print(f"[v9 local distill] {song} | {kb} | {stem} -> {seed}", flush=True)
        clean_rep = stem_cleaner.clean_stem(
            stem_dir, stem, out_dir=os.path.join(run_root, "cleaned"), song_name=song
        )
        cleaned_wav = clean_rep["cleaned_wav"]
        init_cfg = _seed_default_cfg(seed, registry)

        # Render baseline (iter 0)
        b0 = vcs.compile_and_render(
            song, kb, stem, init_cfg, os.path.join(run_root, "iter_00"), cached_clean_wav=cleaned_wav
        )
        m0 = pe.evaluate_pair(
            cleaned_wav, b0["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed,
        )
        cached_events = b0.get("events")
        target_midi = b0.get("target_midi")

        # Stage 1: analytical auto-EQ (iter 1)
        aeq_cfg = tl._analytical_auto_eq(b0["config"], m0)
        b1 = vcs.compile_and_render(
            song, kb, stem, aeq_cfg, os.path.join(run_root, "iter_01"),
            cached_clean_wav=cleaned_wav, cached_target_midi=target_midi, cached_events=cached_events,
        )
        m1 = pe.evaluate_pair(
            cleaned_wav, b1["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed,
        )

        # Stage 2: bounded local DSP Powell optimization (iter 2)
        opt_cfg, _bef, _aft = tl._local_dsp_optimize(
            song, kb, stem, b0["config"], cleaned_wav, target_midi, run_root, cached_events=cached_events
        )
        b2 = vcs.compile_and_render(
            song, kb, stem, opt_cfg, os.path.join(run_root, "iter_02"),
            cached_clean_wav=cleaned_wav, cached_target_midi=target_midi, cached_events=cached_events,
        )
        m2 = pe.evaluate_pair(
            cleaned_wav, b2["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed,
        )

        # Score each candidate with joint local_score + CLAP similarity (no clipping)
        cands = [(b0, m0), (b1, m1), (b2, m2)]
        traj = []
        best_idx = 0
        best_rank = -1e9
        for idx, (b_i, m_i) in enumerate(cands):
            clap_i = float(m_i.get("clap_sim") or 0.0)
            ls_i = float(m_i["local_score"])
            pen_i = 0.15 * pe.eq_effort_penalty(b_i["config"]["sfz"])
            clip_p = -50.0 if m_i.get("clipping") else 0.0
            rank_i = ls_i + 15.0 * clap_i - pen_i + clip_p
            # Synthetic equivalent match_score scaled from local_score + clap_sim
            pseudo_ms = round(float(np.clip(3.0 + 0.045 * ls_i + 2.5 * clap_i, 3.0, 9.2)), 2)
            traj.append({
                "iter": idx,
                "config": b_i["config"],
                "cleaned_wav": os.path.abspath(cleaned_wav),
                "sfz_path": os.path.abspath(b_i["sfz_path"]),
                "audition_wav": os.path.abspath(b_i["audition_wav"]),
                "local_metrics": m_i,
                "match_score": pseudo_ms,
                "accepted": bool(ls_i >= 55.0 and not m_i.get("clipping")),
            })
            if rank_i > best_rank:
                best_rank = rank_i
                best_idx = idx

        we = traj[best_idx]
        best_ls = float(we["local_metrics"]["local_score"])
        best_clap = float(we["local_metrics"].get("clap_sim") or 0.0)
        passed = (not we["local_metrics"].get("clipping")) and (best_ls >= 45.0 or best_clap >= 0.55)
        print(
            f"  -> winner=iter_{best_idx} ls={m0['local_score']}->{best_ls} "
            f"ltas={we['local_metrics']['ltas_mae_db']}dB clap={best_clap:.3f} passed={passed}",
            flush=True,
        )
        if not passed:
            continue

        if register_if_good:
            mkey = f"{song}|{stem}"
            if mkey not in manifest:
                manifest[mkey] = {
                    "status": "verified",
                    "seed": seed,
                    "note": f"v9 local-CLAP verified (ls={best_ls:.1f}, clap={best_clap:.3f})",
                }
                manifest_updated = True

        out_dir = os.path.join(TRAJ_V9_ROOT, slug)
        os.makedirs(out_dir, exist_ok=True)
        traj_path = os.path.join(out_dir, f"{kb_ascii}_{stem}_trajectory.json")
        doc = {
            "protocol": "deep_v9_local_dsp",
            "song": song,
            "keyboard": kb,
            "stem": stem,
            "converged": bool(best_ls >= 62.0 and best_clap >= 0.65),
            "n_iters_run": len(traj),
            "winner_idx": best_idx,
            "iter0_match_score": traj[0]["match_score"],
            "best_match_score": we["match_score"],
            "iter0_local_score": float(m0["local_score"]),
            "best_local_score": best_ls,
            "seed_switched": False,
            "start_seed": seed,
            "best_seed": seed,
            "verified_seed": seed,
            "best_sfz_path": we["sfz_path"],
            "best_wav_path": we["audition_wav"],
            "trajectory": traj,
        }
        with open(traj_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        summary_rows.append({
            "song": song, "stem": stem, "seed": seed,
            "ls_before": float(m0["local_score"]), "ls_after": best_ls,
            "clap": best_clap, "traj_path": traj_path,
        })

    if manifest_updated:
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"[v9 local distill] Updated {MANIFEST_PATH}", flush=True)

    print(json.dumps({
        "n_distilled": len(summary_rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rows": summary_rows,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
