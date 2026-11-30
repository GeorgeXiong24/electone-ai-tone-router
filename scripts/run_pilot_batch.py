"""Batch runner for Phase 1.1 Pilot across multiple songs (resumable)."""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_paths  # noqa: E402
import teacher_loop as tl  # noqa: E402

PILOT_ROOT = os.path.join(_cache_env.WORKSPACE, "ai_trainer")
DEFAULT_MANIFEST = os.path.join(PILOT_ROOT, "pilot_manifest.json")


def _stem_rms_db(path):
    import soundfile as sf
    y, _ = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    return round(20.0 * float(np.log10(rms)), 2)


def discover_targets():
    """Scan workspace/stems/ and pick the strongest active melodic/harmonic stem per song."""
    stems_root = os.path.join(_cache_env.WORKSPACE, "stems")
    targets = []
    if not os.path.isdir(stems_root):
        return targets

    for song in sorted(os.listdir(stems_root)):
        sdir = os.path.join(stems_root, song)
        if not os.path.isdir(sdir) or song.startswith("."):
            continue
        rms_map = {}
        for stem in ("guitar", "piano", "other", "bass"):
            for ext in (".flac", ".wav"):
                p = os.path.join(sdir, f"{stem}{ext}")
                if os.path.isfile(p):
                    rms_map[stem] = _stem_rms_db(p)
                    break
        if not rms_map:
            continue
        # Prefer melodic/harmonic stems over bass unless bass is the only active one
        melodic = {k: v for k, v in rms_map.items() if k in ("guitar", "piano", "other") and v > -42.0}
        if melodic:
            best_stem = max(melodic, key=lambda k: melodic[k])
        else:
            best_stem = max(rms_map, key=lambda k: rms_map[k])

        if best_stem == "bass":
            kb = "pedal"
        elif best_stem in ("piano", "other") and "guitar" in song or "piano" in song or "violin" in song or "sax" in song or "flute" in song or "electric" in song:
            kb = "right" if best_stem in ("piano", "other") else "left"
        else:
            kb = "left"

        group = "Guitar/Piano" if (best_stem in ("guitar", "piano") or "guitar" in song or "piano" in song) else "Other Voices"
        targets.append({
            "song": song,
            "keyboard": kb,
            "stem": best_stem,
            "group": group,
            "rms_dbfs": rms_map,
        })
    return targets


def run_batch(targets, max_iters=3, force=False):
    results = []
    for t in targets:
        song = t["song"]
        kb = t["keyboard"]
        stem = t["stem"]
        group = t.get("group", "")
        slug = tone_paths.song_slug(song)
        kb_ascii = tone_paths.ascii_keyboard(tl.vcs._KB_MAP.get(kb, kb))
        traj_path = os.path.join(PILOT_ROOT, "trajectories", slug, f"{kb_ascii}_{stem}_trajectory.json")

        if (not force) and os.path.isfile(traj_path):
            try:
                existing = json.load(open(traj_path, encoding="utf-8"))
                if len(existing.get("trajectory", [])) >= max_iters:
                    print(f"[skip] {song} | {kb} | {stem} (already {len(existing['trajectory'])} iters)")
                    existing["group"] = group
                    existing["trajectory_path"] = os.path.abspath(traj_path)
                    results.append(existing)
                    continue
            except Exception:
                pass

        print(f"\n=== PILOT: {song} | {kb} | {stem} ({group}) ===")
        try:
            res = tl.run_teacher_loop(song, kb, stem, max_iters=max_iters, apply=False)
            res["group"] = group
            results.append(res)
        except Exception as e:
            print(f"[ERROR] {song} | {kb} | {stem}: {e}")
            results.append({
                "song": song,
                "keyboard": kb,
                "stem": stem,
                "group": group,
                "error": str(e),
            })

    summary_json = os.path.join(PILOT_ROOT, "pilot_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Write readable Markdown table
    lines = [
        "# Phase 1.1 Pilot Summary",
        "",
        "| Song | Group | KB | Stem | Iter 0 Score | Best Score | Delta | LTAS MAE (dB) | Winner Iter | Blind A/B | SFZ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['song']} | {r.get('group','')} | {r['keyboard']} | {r['stem']} | ERROR | - | - | - | - | - | {r['error'][:60]} |")
            continue
        traj = r.get("trajectory", [])
        s0 = traj[0]["local_metrics"]["local_score"] if traj else 0.0
        w_idx = r.get("winner_idx", 0)
        best_s = r.get("best_local_score", s0)
        ltas = traj[w_idx]["local_metrics"]["ltas_mae_db"] if traj else "-"
        ab_wins = sum(1 for e in traj if (e.get("ab_verdict") or {}).get("winner") == "new")
        sfz_name = os.path.basename(r.get("best_sfz_path", ""))
        lines.append(
            f"| {r['song']} | {r.get('group','')} | {r['keyboard']} | {r['stem']} | "
            f"{s0:.2f} | {best_s:.2f} | {best_s - s0:+.2f} | {ltas} | {w_idx} | {ab_wins} wins | `{sfz_name}` |"
        )

    summary_md = os.path.join(PILOT_ROOT, "pilot_summary.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved {summary_json} and {summary_md}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Phase 1.1 pilot batch.")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--auto", action="store_true", help="Auto-discover stems from workspace/stems/")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.auto or not os.path.isfile(args.manifest):
        targets = discover_targets()
        os.makedirs(PILOT_ROOT, exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(targets, f, ensure_ascii=False, indent=2)
    else:
        with open(args.manifest, encoding="utf-8") as f:
            targets = json.load(f)

    run_batch(targets, max_iters=args.max_iters, force=args.force)
