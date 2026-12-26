"""End-to-end audio rendering benchmark for deep_v11 vs deep_v10 vs deep_v9 vs deep_v8.

Runs production inference on the exact 7-song / 10-stem E2E benchmark suite, regenerates
`韦礼安 - 女孩` production SFZ manifests via `build_song_tone.build_song_instruments_student`,
and writes `workspace/ai_trainer/reports/v11_e2e_verification.json` with BOTH strict legacy
`local_score` (exact v8/v9/v10 ruler) and perceptual `audible_score`.
"""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import build_song_tone as bst  # noqa: E402
import infer_student as ist  # noqa: E402

CKPT_V11 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_v11.pt")
V8_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v8_e2e_verification.json")
V9_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v9_e2e_verification.json")
V10_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v10_e2e_verification.json")
V11_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v11_e2e_verification.json")

SONGS = [
    "p13b_11_ep_soul",
    "p13b_01_trumpet_jazz",
    "p13b_05_organ_pipe",
    "v8_electric_guitar_04",
    "pilot_07_electric_piano",
    "v8_flute_04",
]


def main():
    t0 = time.perf_counter()
    summary = []
    for song in SONGS:
        print(f"[v11 e2e] Running inference on: {song}", flush=True)
        inf = ist.run_inference(song, ckpt_path=CKPT_V11, report_prefix="v11_final", polish=True, polish_evals=10)
        for r in inf.get("results", []):
            em = r.get("perceptual_eval") or {}
            pi = r.get("polish_info") or {}
            sfz_c = r["voice_config"]["sfz"]
            summary.append({
                "song": song,
                "kb": r["keyboard"],
                "stem": r["stem"],
                "seed": r["predicted_seed"],
                "variant": r.get("seed_variant", "default"),
                "transcriber": r.get("transcriber", "-"),
                "routing": r["routing_reason"],
                "cutoff_hz": sfz_c["cutoff_hz"],
                "before_ls": pi.get("before_local_score"),
                "after_ls": em.get("local_score"),
                "audible_score": em.get("audible_score"),
                "ltas_mae": em.get("ltas_mae_db"),
                "mfcc_dist": em.get("mfcc_dist"),
                "attack_delta_ms": em.get("attack_delta_ms"),
                "clap": em.get("clap_sim"),
                "peak_dbfs": r["render_info"]["peak_dbfs"],
                "clipping": em.get("clipping"),
                "audition_wav": r["audition_wav"],
            })

    print("[v11 e2e] Building production SFZ + Cantabile manifest for: 韦礼安 - 女孩", flush=True)
    prod = bst.build_song_instruments_student("韦礼安 - 女孩", ckpt_path=CKPT_V11, polish=True)
    for kb_cn, info in prod.get("keyboards", {}).items():
        em = info.get("perceptual_eval") or {}
        pi = info.get("polish_info") or {}
        summary.append({
            "song": "韦礼安 - 女孩 (prod)",
            "kb": kb_cn,
            "stem": info.get("source_stem"),
            "seed": info.get("seed_instrument"),
            "variant": pi.get("seed_variant", "default"),
            "transcriber": pi.get("transcriber", "-"),
            "routing": info.get("routing_reason"),
            "sfz": info.get("sfz"),
            "before_ls": pi.get("before_local_score"),
            "after_ls": em.get("local_score"),
            "audible_score": em.get("audible_score"),
            "ltas_mae": em.get("ltas_mae_db"),
            "mfcc_dist": em.get("mfcc_dist"),
            "attack_delta_ms": em.get("attack_delta_ms"),
            "clap": em.get("clap_sim"),
            "clipping": em.get("clipping"),
            "audition_wav": info.get("audition_wav"),
        })

    def _load_map(p):
        m = {}
        if os.path.isfile(p):
            for row in json.load(open(p, encoding="utf-8")).get("summary", []):
                m[(row["song"], row["stem"])] = row
        return m

    v8_map = _load_map(V8_VERIF)
    v9_map = _load_map(V9_VERIF)
    v10_map = _load_map(V10_VERIF)

    comparisons = []
    for row in summary:
        k = (row["song"], row["stem"])
        if k in v10_map or k in v9_map or k in v8_map:
            r8 = v8_map.get(k, {})
            r9 = v9_map.get(k, {})
            r10 = v10_map.get(k, {})
            comparisons.append({
                "song": row["song"],
                "stem": row["stem"],
                "v9_seed": r9.get("seed"),
                "v10_seed": r10.get("seed"),
                "v11_seed": row["seed"],
                "v11_variant": row.get("variant"),
                "v11_transcriber": row.get("transcriber"),
                "v8_after_ls": r8.get("after_ls"),
                "v9_after_ls": r9.get("after_ls"),
                "v10_after_ls": r10.get("after_ls"),
                "v11_before_ls": row.get("before_ls"),
                "v11_after_ls": row.get("after_ls"),
                "v11_audible_score": row.get("audible_score"),
                "v9_ltas_mae": r9.get("ltas_mae"),
                "v10_ltas_mae": r10.get("ltas_mae"),
                "v11_ltas_mae": row.get("ltas_mae"),
                "v10_clap": r10.get("clap"),
                "v11_clap": row.get("clap"),
            })

    eval_rows = [r for r in comparisons if r["v11_after_ls"] is not None]
    agg = {}
    if eval_rows:
        agg = {
            "n_stems": len(eval_rows),
            "mean_v9_after_ls": round(float(np.mean([r["v9_after_ls"] for r in eval_rows if r["v9_after_ls"] is not None])), 2),
            "mean_v10_after_ls": round(float(np.mean([r["v10_after_ls"] for r in eval_rows if r["v10_after_ls"] is not None])), 2),
            "mean_v11_before_ls": round(float(np.mean([r["v11_before_ls"] for r in eval_rows if r["v11_before_ls"] is not None])), 2),
            "mean_v11_after_ls": round(float(np.mean([r["v11_after_ls"] for r in eval_rows])), 2),
            "mean_v11_audible_score": round(float(np.mean([r["v11_audible_score"] for r in eval_rows if r["v11_audible_score"] is not None])), 2),
            "mean_v9_ltas_mae": round(float(np.mean([r["v9_ltas_mae"] for r in eval_rows if r["v9_ltas_mae"] is not None])), 2),
            "mean_v10_ltas_mae": round(float(np.mean([r["v10_ltas_mae"] for r in eval_rows if r["v10_ltas_mae"] is not None])), 2),
            "mean_v11_ltas_mae": round(float(np.mean([r["v11_ltas_mae"] for r in eval_rows])), 2),
            "mean_v10_clap": round(float(np.mean([r["v10_clap"] for r in eval_rows if r["v10_clap"] is not None])), 4),
            "mean_v11_clap": round(float(np.mean([r["v11_clap"] for r in eval_rows if r["v11_clap"] is not None])), 4),
        }

    payload = {
        "checkpoint": os.path.abspath(CKPT_V11),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "summary": summary,
        "comparisons": comparisons,
        "prod_manifests": prod.get("manifests"),
        "prod_disk_budget": prod.get("disk_budget"),
        "prod_ok": prod.get("ok"),
    }
    with open(V11_VERIF, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\n=== deep_v11 E2E AGGREGATE ===", flush=True)
    print(json.dumps(agg, ensure_ascii=False, indent=2), flush=True)
    for c in eval_rows:
        print(
            f"  {c['song'][:22]:22s}|{c['stem']:6s} | {c['v11_seed']:15s}[{str(c['v11_variant']):16s}] "
            f"| v9={c['v9_after_ls']} -> v10={c['v10_after_ls']} -> v11={c['v11_after_ls']} (aud={c['v11_audible_score']}) "
            f"| ltas {c['v10_ltas_mae']}->{c['v11_ltas_mae']}dB | clap {c['v10_clap']}->{c['v11_clap']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
