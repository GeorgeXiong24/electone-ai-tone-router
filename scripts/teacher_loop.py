"""Command Code Teacher Loop: Qwen3.8-Omni-Flash (Vision Critic) + DeepSeek-V4.1-Flash (Planner).

Runs up to `max_iters` closed-loop iterations per (song, keyboard, stem),
logging full trajectories under `workspace/ai_trainer/trajectories/<slug>/`
and exporting the winning SFZ + samples under `workspace/ai_trainer/pilot/<slug>/<kb>/`.
"""
import argparse
import base64
import json
import os
import re
import shutil
import sys
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_paths  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

COMMANDCODE_URL = "https://api.commandcode.ai/provider/v1/chat/completions"
QWEN_MODEL = "Qwen/Qwen3.8-Omni-Flash"
DEEPSEEK_MODEL = "deepseek/deepseek-v4.1-flash"


def _get_api_key():
    key = os.environ.get("COMMANDCODE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "COMMANDCODE_API_KEY environment variable is not set. "
            "Export it before running teacher_loop.py."
        )
    return key


def _call_commandcode(model, messages, *, max_tokens=2048, temperature=0.2, timeout=150):
    import socket
    api_key = _get_api_key()
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    for attempt in range(2):
        req = urllib.request.Request(
            COMMANDCODE_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.4.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except (TimeoutError, socket.timeout) as e:
            if attempt == 0:
                print(f"  [retry] {model} timed out ({timeout}s), retrying once...")
                continue
            raise
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (502, 503, 504, 524) and attempt == 0:
                print(f"  [retry] {model} HTTP {e.code}, retrying once...")
                continue
            raise RuntimeError(f"CommandCode HTTP {e.code}: {err_body[:400]}") from e

    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = msg["reasoning_content"].strip()
    return content, data.get("usage", {})


def _extract_json(text):
    """Extract the first JSON object from model output, stripping markdown fences."""
    cleaned = re.sub(r"```(?:json)?\s*", "", text)
    cleaned = cleaned.replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"Could not parse JSON from response: {text[:300]}")


def _encode_png_data_uri(png_path):
    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def qwen_critique_absolute(png_path, metrics):
    """Iteration 0: Qwen evaluates Reference (top) vs Candidate (bottom) + LTAS strip."""
    prompt = (
        "You are an expert acoustic & synthesizer sound-design critic.\n"
        "Look at the diagnostic image:\n"
        "- Top spectrogram (40Hz-10kHz): Reference cleaned instrument stem.\n"
        "- Middle spectrogram (40Hz-10kHz): Candidate SFZ plugin render.\n"
        "- Bottom strip: Octave-band LTAS delta bars (orange=candidate too loud, blue=candidate too quiet).\n\n"
        f"Local DSP metrics:\n{json.dumps(metrics, indent=2)}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"defects": ["..."], "timbre_gap": "1-2 sentence summary", '
        '"directions": ["brighter|darker|tighter_low_end|more_air|softer_attack|sharper_attack|longer_release|less_noise|more_bleed_clean"], '
        '"confidence": 0.0}'
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _encode_png_data_uri(png_path)}},
        ],
    }]
    raw, usage = _call_commandcode(QWEN_MODEL, messages, max_tokens=4096, temperature=0.2)
    parsed = _extract_json(raw)
    parsed["_usage"] = usage
    return parsed


def qwen_critique_blind_ab(png_path, metrics_a, metrics_b):
    """Iteration >= 1: Qwen performs blind A/B preference against Reference (top)."""
    prompt = (
        "You are an expert acoustic & synthesizer sound-design critic doing a BLIND A/B test.\n"
        "Look at the 3-panel Mel spectrogram (40Hz-10kHz):\n"
        "- Top: Reference cleaned instrument stem.\n"
        "- Middle: Candidate A.\n"
        "- Bottom: Candidate B.\n\n"
        f"Candidate A local metrics: {json.dumps(metrics_a)}\n"
        f"Candidate B local metrics: {json.dumps(metrics_b)}\n\n"
        "Which candidate (A or B) matches the Reference's harmonic structure, brightness, and envelope better?\n"
        "Return ONLY valid JSON:\n"
        '{"prefer": "A"|"B"|"tie", "defects": ["..."], '
        '"directions": ["brighter|darker|tighter_low_end|more_air|softer_attack|sharper_attack|longer_release|less_noise|more_bleed_clean"], '
        '"confidence": 0.0}'
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _encode_png_data_uri(png_path)}},
        ],
    }]
    raw, usage = _call_commandcode(QWEN_MODEL, messages, max_tokens=4096, temperature=0.2)
    parsed = _extract_json(raw)
    parsed["_usage"] = usage
    return parsed


def deepseek_plan_next(current_cfg, metrics, qwen_critique):
    """DeepSeek-V4.1-Flash proposes the next bounded VoiceConfig JSON."""
    eng = current_cfg.get("engine", "anchor_sfz")
    seed = current_cfg.get("seed_instrument", "none")
    prompt = (
        "You are an expert SFZ & DSP voice-config planner.\n"
        "Given the current VoiceConfig, local spectral/envelope metrics, and Qwen's visual critique, "
        "propose an improved VoiceConfig JSON to bring the rendered SFZ closer to the reference stem.\n\n"
        f"Current VoiceConfig:\n{json.dumps(current_cfg, indent=2)}\n\n"
        f"Allowed Parameter Bounds:\n{json.dumps(vcs.PARAM_BOUNDS, indent=2)}\n\n"
        f"Local DSP Metrics (cand vs ref):\n{json.dumps(metrics, indent=2)}\n\n"
        f"Qwen Critique:\n{json.dumps(qwen_critique, indent=2)}\n\n"
        "Rules:\n"
        f"1. Keep 'engine' as '{eng}', 'seed_instrument' as '{seed}', and keep 'cleaning' parameters unchanged.\n"
        "2. Optimize 'sfz' (cutoff_hz, fil_veltrack, amp_veltrack, ampeg_attack, ampeg_release, "
        "resonance, eq1_db, eq2_db, eq3_db, lfo_vibrato_cents, lfo_vibrato_hz) "
        + ("and 'sampling' (comb_cents, comb_attenuate_db, attack_keep_ms, sustain_len_s) " if eng == "anchor_sfz" else "")
        + "based on band_delta_db and Qwen's critique. Keep lfo_vibrato_cents=0 (seeds already have natural recorded vibrato).\n"
        "3. Output ONLY the complete VoiceConfig JSON object, no markdown or extra text."
    )
    messages = [{"role": "user", "content": prompt}]
    raw, usage = _call_commandcode(DEEPSEEK_MODEL, messages, max_tokens=8192, temperature=0.2)
    parsed = _extract_json(raw)
    parsed["engine"] = eng
    parsed["seed_instrument"] = seed
    clean_cfg, clamped = vcs.validate_and_clamp(parsed)
    return clean_cfg, clamped, usage


def run_teacher_loop(song, keyboard, stem, max_iters=3, apply=False,
                     initial_engine="anchor_sfz", initial_seed="none",
                     initial_cfg=None):
    """Execute the closed-loop teacher optimization for one (song, keyboard, stem)."""
    import copy
    slug = tone_paths.song_slug(song)
    kb_ascii = tone_paths.ascii_keyboard(vcs._KB_MAP.get(keyboard, keyboard))
    run_root = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "runs", slug, f"{kb_ascii}_{stem}")
    os.makedirs(run_root, exist_ok=True)

    trajectory = []
    best_idx = 0
    best_entry = None
    if initial_cfg is not None:
        current_cfg, _ = vcs.validate_and_clamp(copy.deepcopy(initial_cfg))
    else:
        current_cfg = copy.deepcopy(vcs.DEFAULT_CONFIG)
        current_cfg["engine"] = initial_engine
        current_cfg["seed_instrument"] = initial_seed
        if initial_engine == "seed_sfz" and os.path.isfile(vcs.SEED_REGISTRY_PATH):
            reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
            if initial_seed in reg:
                info = reg[initial_seed]
                current_cfg["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
                current_cfg["sfz"]["ampeg_attack"] = info["default_attack"]
                current_cfg["sfz"]["ampeg_release"] = info["default_release"]
                current_cfg["sfz"]["lfo_vibrato_cents"] = 0.0
    locked_clean_wav = None
    locked_anchors = None

    for it in range(max_iters):
        iter_dir = os.path.join(run_root, f"iter_{it}")
        print(f"[iter {it}/{max_iters-1}] compiling & rendering {song} | {keyboard} | {stem} ...")
        build = vcs.compile_and_render(
            song, keyboard, stem, current_cfg, iter_dir,
            cached_clean_wav=locked_clean_wav,
            cached_anchors=locked_anchors,
        )
        if it == 0:
            locked_clean_wav = build["cleaned_wav"]
            locked_anchors = build["anchors_raw"]
        metrics = pe.evaluate_pair(build["cleaned_wav"], build["audition_wav"])

        if it == 0:
            png_path = os.path.join(iter_dir, "diag_abs.png")
            png_info = pe.render_diagnostic_png(build["cleaned_wav"], build["audition_wav"], png_path)
            print(f"[iter {it}] calling Qwen3.8-Omni-Flash (absolute) ...")
            critique = qwen_critique_absolute(png_path, metrics)
            ab_verdict = None
            is_new_best = True
        else:
            png_path = os.path.join(iter_dir, "diag_ab.png")
            png_info = pe.render_diagnostic_png(
                build["cleaned_wav"],
                best_entry["audition_wav"],
                png_path,
                blind_b_wav=build["audition_wav"],
                randomize_order=True,
            )
            mapping = png_info["mapping"]  # {"A": "cand_1"|"cand_2", "B": ...}
            # cand_1 = best_so_far, cand_2 = new_cand
            if mapping["A"] == "cand_1":
                m_a, m_b = best_entry["local_metrics"], metrics
            else:
                m_a, m_b = metrics, best_entry["local_metrics"]

            print(f"[iter {it}] calling Qwen3.8-Omni-Flash (blind A/B) ...")
            critique = qwen_critique_blind_ab(png_path, m_a, m_b)
            pref = str(critique.get("prefer", "tie")).upper()
            winner_tag = mapping.get(pref, "tie") if pref in ("A", "B") else "tie"
            ab_verdict = {
                "raw_prefer": pref,
                "mapping": mapping,
                "winner": "best_so_far" if winner_tag == "cand_1" else ("new" if winner_tag == "cand_2" else "tie"),
            }
            # Update best if new candidate has no clipping, improves local_score, and Qwen prefers new or tie
            dsp_improved = metrics["local_score"] >= best_entry["local_metrics"]["local_score"]
            qwen_ok = ab_verdict["winner"] in ("new", "tie")
            is_new_best = (not metrics["clipping"]) and dsp_improved and qwen_ok

        entry = {
            "iter": it,
            "config": build["config"],
            "clamped": build["clamped"],
            "sfz_path": build["sfz_path"],
            "audition_wav": build["audition_wav"],
            "cleaned_wav": build["cleaned_wav"],
            "render_info": build["render_info"],
            "n_anchors_kept": build["n_anchors_kept"],
            "n_anchors_dropped": build["n_anchors_dropped"],
            "anchor_midis": build["anchor_midis"],
            "local_metrics": metrics,
            "diagnostic_png": png_info["png_path"],
            "qwen_critique": critique,
            "ab_verdict": ab_verdict,
        }
        trajectory.append(entry)
        if is_new_best:
            best_idx = it
            best_entry = entry

        print(
            f"[iter {it}] local_score={metrics['local_score']} ltas_mae={metrics['ltas_mae_db']}dB "
            f"centroid={metrics['centroid_cand_hz']}/{metrics['centroid_ref_hz']}Hz "
            f"ab={ab_verdict['winner'] if ab_verdict else 'baseline'}"
        )

        if it + 1 < max_iters:
            print(f"[iter {it}] calling DeepSeek-V4.1-Flash to plan iter {it+1} ...")
            next_cfg, _next_clamped, ds_usage = deepseek_plan_next(
                best_entry["config"], best_entry["local_metrics"], critique
            )
            entry["deepseek_usage"] = ds_usage
            current_cfg = next_cfg

    # Export winning SFZ (+ samples if anchor_sfz) to pilot directory
    pilot_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "pilot", slug, kb_ascii)
    os.makedirs(pilot_dir, exist_ok=True)
    pilot_samples = os.path.join(pilot_dir, "samples")
    src_samples = os.path.join(os.path.dirname(best_entry["sfz_path"]), "samples")
    if os.path.isdir(pilot_samples):
        shutil.rmtree(pilot_samples)
    if os.path.isdir(src_samples):
        shutil.copytree(src_samples, pilot_samples)
    pilot_sfz = os.path.join(pilot_dir, os.path.basename(best_entry["sfz_path"]))
    shutil.copy2(best_entry["sfz_path"], pilot_sfz)
    pilot_wav = os.path.join(pilot_dir, "audition.wav")
    shutil.copy2(best_entry["audition_wav"], pilot_wav)

    traj_dir = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories", slug)
    os.makedirs(traj_dir, exist_ok=True)
    traj_path = os.path.join(traj_dir, f"{kb_ascii}_{stem}_trajectory.json")

    summary = {
        "song": song,
        "keyboard": keyboard,
        "stem": stem,
        "winner_idx": best_idx,
        "best_local_score": best_entry["local_metrics"]["local_score"],
        "best_sfz_path": os.path.abspath(pilot_sfz),
        "best_wav_path": os.path.abspath(pilot_wav),
        "trajectory": trajectory,
    }
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    summary["trajectory_path"] = os.path.abspath(traj_path)

    if apply:
        target_dir = tone_paths.plugin_dir(os.path.join(_cache_env.WORKSPACE, "tone"), song, vcs._KB_MAP.get(keyboard, keyboard), "sfizz")
        os.makedirs(target_dir, exist_ok=True)
        shutil.copy2(pilot_sfz, os.path.join(target_dir, os.path.basename(pilot_sfz)))
        dst_samp = os.path.join(target_dir, "samples")
        if os.path.isdir(dst_samp):
            shutil.rmtree(dst_samp)
        if os.path.isdir(pilot_samples):
            shutil.copytree(pilot_samples, dst_samp)

    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Command Code Qwen+DeepSeek teacher loop.")
    ap.add_argument("--song", required=True)
    ap.add_argument("--keyboard", default="left", choices=["right", "left", "pedal", "右手", "左手", "脚"])
    ap.add_argument("--stem", default="guitar")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--engine", default="anchor_sfz", choices=["anchor_sfz", "seed_sfz"])
    ap.add_argument("--seed-instrument", default="none")
    ap.add_argument("--apply", action="store_true", help="Also copy winning SFZ to workspace/tone/")
    args = ap.parse_args()

    res = run_teacher_loop(
        args.song, args.keyboard, args.stem,
        max_iters=args.max_iters, apply=args.apply,
        initial_engine=args.engine, initial_seed=args.seed_instrument,
    )
    print(json.dumps({
        "song": res["song"],
        "keyboard": res["keyboard"],
        "stem": res["stem"],
        "winner_idx": res["winner_idx"],
        "best_local_score": res["best_local_score"],
        "best_sfz_path": res["best_sfz_path"],
        "best_wav_path": res["best_wav_path"],
        "trajectory_path": res["trajectory_path"],
    }, ensure_ascii=False, indent=2))
