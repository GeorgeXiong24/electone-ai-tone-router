"""End-to-end audio rendering benchmark for deep_v9 vs deep_v8 (sfizz_render + CLAP + LTAS).

Runs production inference on the exact deep_v8 E2E suite PLUS the two held-out v8 failure
tracks (`pilot_07_electric_piano`, `v8_flute_04`), updates `韦礼安 - 女孩` production SFZ
manifests via `build_song_tone.build_song_instruments_student`, and writes
`workspace/ai_trainer/reports/v9_e2e_verification.json`.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import build_song_tone as bst  # noqa: E402
import infer_student as ist  # noqa: E402

CKPT_V9 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_v9.pt")
V8_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v8_e2e_verification.json")
V9_VERIF = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "reports", "v9_e2e_verification.json")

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
        print(f"[v9 e2e] Running inference on: {song}", flush=True)
        inf = ist.run_inference(song, ckpt_path=CKPT_V9, report_prefix="v9_final", polish=True)
        for r in inf.get("results", []):
            em = r.get("perceptual_eval") or {}
            pi = r.get("polish_info") or {}
            sfz_c = r["voice_config"]["sfz"]
            summary.append({
                "song": song,
                "kb": r["keyboard"],
                "stem": r["stem"],
                "seed": r["predicted_seed"],
                "routing": r["routing_reason"],
                "cutoff_hz": sfz_c["cutoff_hz"],
                "before_ls": pi.get("before_local_score"),
                "after_ls": em.get("local_score"),
                "ltas_mae": em.get("ltas_mae_db"),
                "clap": em.get("clap_sim"),
                "peak_dbfs": r["render_info"]["peak_dbfs"],
                "clipping": em.get("clipping"),
                "audition_wav": r["audition_wav"],
            })

    print("[v9 e2e] Building production SFZ + Cantabile manifest for: 韦礼安 - 女孩", flush=True)
    prod = bst.build_song_instruments_student("韦礼安 - 女孩", ckpt_path=CKPT_V9, polish=True)
    for kb_cn, info in prod.get("keyboards", {}).items():
        em = info.get("perceptual_eval") or {}
        pi = info.get("polish_info") or {}
        summary.append({
            "song": "韦礼安 - 女孩 (prod)",
            "kb": kb_cn,
            "stem": info.get("source_stem"),
            "seed": info.get("seed_instrument"),
            "routing": info.get("routing_reason"),
            "sfz": info.get("sfz"),
            "before_ls": pi.get("before_local_score"),
            "after_ls": em.get("local_score"),
            "ltas_mae": em.get("ltas_mae_db"),
            "clap": em.get("clap_sim"),
            "clipping": em.get("clipping"),
            "audition_wav": info.get("audition_wav"),
        })

    # Side-by-side diff vs v8_e2e_verification.json where entries match
    v8_map = {}
    if os.path.isfile(V8_VERIF):
        v8_doc = json.load(open(V8_VERIF, encoding="utf-8"))
        for row in v8_doc.get("summary", []):
            v8_map[(row["song"], row["stem"])] = row

    comparisons = []
    for row in summary:
        k = (row["song"], row["stem"])
        if k in v8_map:
            old = v8_map[k]
            comparisons.append({
                "song": row["song"],
                "stem": row["stem"],
                "v8_seed": old["seed"],
                "v9_seed": row["seed"],
                "v8_before_ls": old.get("before_ls"),
                "v9_before_ls": row.get("before_ls"),
                "v8_after_ls": old.get("after_ls"),
                "v9_after_ls": row.get("after_ls"),
                "v8_ltas_mae": old.get("ltas_mae"),
                "v9_ltas_mae": row.get("ltas_mae"),
                "v8_clap": old.get("clap"),
                "v9_clap": row.get("clap"),
            })

    payload = {
        "checkpoint": os.path.abspath(CKPT_V9),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "v8_vs_v9_comparisons": comparisons,
        "prod_manifests": prod.get("manifests"),
        "prod_disk_budget": prod.get("disk_budget"),
        "prod_ok": prod.get("ok"),
    }
    with open(V9_VERIF, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
