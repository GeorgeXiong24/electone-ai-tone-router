"""Command Code Teacher Loop: Qwen3.8-Omni-Flash (Vision Critic) + DeepSeek-V4.1-Flash (Planner).

Runs up to `max_iters` closed-loop iterations per (song, keyboard, stem),
logging full trajectories under `workspace/ai_trainer/trajectories/<slug>/`
and exporting the winning SFZ + samples under `workspace/ai_trainer/pilot/<slug>/<kb>/`.
"""
import argparse
import base64
import http.client
import json
import os
import re
import shutil
import ssl
import sys
import time
import urllib.request
import urllib.error
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_paths  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import student_model as sm  # noqa: E402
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
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    for attempt in range(7):
        req = urllib.request.Request(
            COMMANDCODE_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.4.0",
                "Connection": "close",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 504, 520, 522, 524) and attempt < 6:
                wait_s = min(25, 4 * (attempt + 1))
                print(f"  [retry] {model} HTTP {e.code}, retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"CommandCode HTTP {e.code}: {err_body[:400]}") from e
        except (TimeoutError, socket.timeout, urllib.error.URLError, ssl.SSLError,
                http.client.HTTPException, ConnectionResetError, OSError) as e:
            if attempt < 6:
                wait_s = min(25, 4 * (attempt + 1))
                print(f"  [retry] {model} network error ({type(e).__name__}), retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise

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


def _call_json_with_retry(model, messages, *, max_tokens, temperature=0.2):
    last_err = None
    for attempt in range(2):
        raw, usage = _call_commandcode(model, messages, max_tokens=max_tokens, temperature=temperature)
        try:
            return _extract_json(raw), usage
        except ValueError as e:
            last_err = e
            if attempt == 0:
                print(f"  [retry] {model} JSON parse failed, retrying once...")
                time.sleep(2)
    raise last_err


def _encode_png_data_uri(png_path):
    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def qwen_critique_absolute(png_path, metrics, current_cfg=None):
    """Qwen evaluates Reference (top) vs Candidate (middle) + LTAS delta strip (bottom)."""
    cfg_block = ""
    if current_cfg is not None:
        cfg_summary = {
            "engine": current_cfg.get("engine"),
            "seed_instrument": current_cfg.get("seed_instrument"),
            "sfz": current_cfg.get("sfz"),
        }
        cfg_block = f"Current Candidate VoiceConfig:\n{json.dumps(cfg_summary, indent=2)}\n\n"

    prompt = (
        "You are an expert acoustic & synthesizer sound-design critic.\n"
        "Look closely at the diagnostic image:\n"
        "- Top spectrogram (40Hz-10kHz): Reference cleaned instrument stem.\n"
        "- Middle spectrogram (40Hz-10kHz): Candidate SFZ plugin render.\n"
        "- Bottom strip: Octave-band LTAS delta bars (orange=candidate too loud, blue=candidate too quiet).\n\n"
        f"{cfg_block}"
        f"Local DSP metrics:\n{json.dumps(metrics, indent=2)}\n\n"
        "Strictly evaluate whether the Candidate SFZ matches the Reference stem's instrument family, harmonic structure, "
        "brightness, low-end balance, and envelope.\n"
        "IMPORTANT: The Candidate SFZ renders the same transcribed 5-second phrase as the Reference stem. "
        "The Candidate SFZ is a dry sample-library render evaluated with light neutral room normalization. "
        "Judge timbre fidelity (instrument identity, harmonic structure, LTAS balance, brightness, and attack/release envelope) "
        "while discounting dry-vs-mastered reverb tail or mix-bleed density differences.\n"
        "Set \"accepted\": true when match_score >= 6.5 and the timbre is a strong playable match for the reference stem.\n"
        "Available seed instruments: [\"piano\", \"electric_piano\", \"acoustic_guitar\", \"bass\", \"violin\", \"strings_ensemble\", \"flute\", \"saxophone\"].\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"match_score": 0.0, "accepted": false, "seed_ok": true, '
        '"recommended_seed": "piano|electric_piano|acoustic_guitar|bass|violin|strings_ensemble|flute|saxophone", '
        '"defects": ["..."], "timbre_gap": "1-2 sentence summary", '
        '"directions": ["brighter|darker|tighter_low_end|more_air|softer_attack|sharper_attack|longer_release|less_noise|switch_seed"], '
        '"advice": "Concrete multi-sentence instructions for DeepSeek on exact SFZ/EQ/cutoff/envelope or seed_instrument changes to make them sound identical.", '
        '"confidence": 0.0}'
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _encode_png_data_uri(png_path)}},
        ],
    }]
    parsed, usage = _call_json_with_retry(QWEN_MODEL, messages, max_tokens=4096, temperature=0.2)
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
    parsed, usage = _call_json_with_retry(QWEN_MODEL, messages, max_tokens=4096, temperature=0.2)
    parsed["_usage"] = usage
    return parsed


def _analytical_auto_eq(cfg, metrics):
    """Analytically target parametric EQ (eq1/2/3 freq+gain) to cancel active-band LTAS deltas."""
    import copy
    out = copy.deepcopy(cfg)
    bd = metrics.get("band_delta_db") or {}
    bw = metrics.get("band_weights") or {}
    if not bd:
        return out

    def active_band(cands):
        valid = [b for b in cands if float(bw.get(b, 1.0)) >= 0.25]
        if not valid:
            return None
        return max(valid, key=lambda b: abs(float(bd.get(b, 0.0))))

    low_b = active_band(("63", "125", "250"))
    mid_b = active_band(("500", "1000", "2000"))
    hi_b = active_band(("4000", "8000"))

    if low_b is not None:
        out["sfz"]["eq1_freq"] = float(low_b)
        out["sfz"]["eq1_db"] = round(-0.75 * float(bd.get(low_b, 0.0)), 3)
    else:
        out["sfz"]["eq1_db"] = 0.0
    if mid_b is not None:
        out["sfz"]["eq2_freq"] = float(mid_b)
        out["sfz"]["eq2_db"] = round(-0.75 * float(bd.get(mid_b, 0.0)), 3)
    if hi_b is not None:
        out["sfz"]["eq3_freq"] = float(hi_b)
        out["sfz"]["eq3_db"] = round(-0.75 * float(bd.get(hi_b, 0.0)), 3)

    d63 = float(bd.get("63", 0.0)) if float(bw.get("63", 1.0)) >= 0.25 else 0.0
    if d63 > 8.0:
        out["sfz"]["hpf_hz"] = round(min(320.0, 65.0 + 7.0 * d63), 1)
    elif d63 < -6.0:
        out["sfz"]["hpf_hz"] = 25.0
    if float(bd.get("4000", 0.0)) > 6.0 and float(bd.get("8000", 0.0)) > 6.0 and float(bw.get("4000", 1.0)) >= 0.25:
        out["sfz"]["cutoff_hz"] = max(1400.0, float(out["sfz"]["cutoff_hz"]) * 0.72)
    clean_cfg, _ = vcs.validate_and_clamp(out)
    return clean_cfg


def _select_seed_pre_eq(song, keyboard, stem, cleaned_wav, target_midi, run_root, allowed_seeds,
                        cached_events=None, student_probs=None):
    """Score each allowed seed PRE-EQ (default params, zero EQ) using CLAP + MFCC + Student prob."""
    import copy
    reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8")) if os.path.isfile(vcs.SEED_REGISTRY_PATH) else {}
    best_score = -1e9
    best_cfg = None
    best_metrics = None
    for cand_seed in allowed_seeds:
        if cand_seed not in reg:
            continue
        info = reg[cand_seed]
        cfg0 = copy.deepcopy(vcs.DEFAULT_CONFIG)
        cfg0["engine"] = "seed_sfz"
        cfg0["seed_instrument"] = cand_seed
        cfg0["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
        cfg0["sfz"]["ampeg_attack"] = info["default_attack"]
        cfg0["sfz"]["ampeg_release"] = info["default_release"]
        cfg0["sfz"]["lfo_vibrato_cents"] = 0.0

        tdir0 = os.path.join(run_root, "pre_eq_seed", cand_seed)
        b0 = vcs.compile_and_render(
            song, keyboard, stem, cfg0, tdir0,
            cached_clean_wav=cleaned_wav, cached_target_midi=target_midi, cached_events=cached_events,
        )
        m0 = pe.evaluate_pair(
            cleaned_wav, b0["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=cand_seed,
        )
        clap_s = float(m0["clap_sim"]) if m0.get("clap_sim") is not None else 0.0
        mfcc_norm = min(1.0, float(m0.get("mfcc_dist", 0.5)) / 0.5)
        stu_p = float((student_probs or {}).get(cand_seed, 1.0 / max(1, len(allowed_seeds))))
        score = 0.45 * clap_s + 0.35 * (1.0 - mfcc_norm) + 0.20 * stu_p
        if not m0["clipping"] and score > best_score:
            best_score = score
            best_cfg = b0["config"]
            best_metrics = m0
    return best_cfg, best_score, best_metrics


def _local_dsp_optimize(song, keyboard, stem, init_cfg, cleaned_wav, target_midi, run_root, cached_events=None):
    """2-stage fast local DSP optimizer: 2-pass auto-EQ + 14-eval Powell over 6 key SFZ params."""
    import copy
    from scipy.optimize import minimize

    seed_name = init_cfg["seed_instrument"]
    opt_dir = os.path.join(run_root, "local_opt")
    os.makedirs(opt_dir, exist_ok=True)

    def eval_cfg(cfg, tag):
        b = vcs.compile_and_render(
            song, keyboard, stem, cfg, os.path.join(opt_dir, tag),
            cached_clean_wav=cleaned_wav, cached_target_midi=target_midi, cached_events=cached_events,
        )
        m = pe.evaluate_pair(
            cleaned_wav, b["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=False, seed_instrument=seed_name,
        )
        obj = float(m["local_score"]) - 0.15 * pe.eq_effort_penalty(b["config"]["sfz"])
        return b["config"], m, obj

    best_cfg, m_init, best_obj = eval_cfg(copy.deepcopy(init_cfg), "init")
    before_score = float(m_init["local_score"])
    best_local = before_score

    # Stage A: 2-pass analytical auto-EQ
    cur_cfg, cur_m = best_cfg, m_init
    for p_idx in range(2):
        cand_cfg = _analytical_auto_eq(cur_cfg, cur_m)
        c_cfg, c_m, c_obj = eval_cfg(cand_cfg, f"autoeq_{p_idx}")
        cur_cfg, cur_m = c_cfg, c_m
        if not c_m["clipping"] and c_obj > best_obj:
            best_obj = c_obj
            best_cfg = c_cfg
            best_local = float(c_m["local_score"])

    # Stage B: Bounded Powell search (maxfev=18) over 7 key params
    opt_params = ["cutoff_hz", "hpf_hz", "eq1_db", "eq2_db", "eq3_db", "ampeg_attack", "ampeg_release"]
    opt_indices = [sm.PARAM_NAMES.index(p) for p in opt_params]
    base_vec = sm.encode_params(best_cfg["sfz"], seed_name)
    x0 = np.array([base_vec[idx] for idx in opt_indices], dtype=np.float64)
    eval_counter = {"n": 0}
    best_track = {"obj": best_obj, "cfg": best_cfg, "local": best_local}

    def powell_obj(x):
        x_clip = np.clip(x, 0.0, 1.0)
        vec = base_vec.copy()
        for j, idx in enumerate(opt_indices):
            vec[idx] = float(x_clip[j])
        cand = sm.decode_params(vec, seed_name)
        tag = f"pw_{eval_counter['n']:02d}"
        eval_counter["n"] += 1
        c_cfg, c_m, c_obj = eval_cfg(cand, tag)
        if not c_m["clipping"] and c_obj > best_track["obj"]:
            best_track["obj"] = c_obj
            best_track["cfg"] = c_cfg
            best_track["local"] = float(c_m["local_score"])
        return -c_obj

    try:
        minimize(
            powell_obj, x0, method="Powell",
            bounds=[(0.0, 1.0)] * len(opt_params),
            options={"maxfev": 18, "xtol": 0.08, "ftol": 0.5},
        )
    except Exception:
        pass

    return best_track["cfg"], before_score, best_track["local"]


def trust_region_polish(song, keyboard, stem, student_cfg, cleaned_wav, run_root,
                        cached_events=None, max_evals=8, prior_weight=1.2):
    """Physics-informed Differentiable Biquad + Envelope Polisher (deep_v10).

    Stage A (Differentiable Joint Spectral Solver, ~15-60 ms + 2 sfizz renders):
      Recovers the exact raw seed spectrum for this song's transcribed phrase and
      jointly optimizes ALL 9 spectral parameters (`cutoff_hz, hpf_hz, fil_veltrack,
      eq1/2/3_db, eq1/2/3_freq`) simultaneously via calibrated RBJ biquad gradients,
      eliminating cutoff-vs-EQ3 conflicts and blind 7-D Powell under-exploration.
      Runs two passes (strict residual pass + balanced prior-anchored pass) and keeps
      whichever scores highest under exact `perceptual_eval.evaluate_pair`.
    Stage B (Focused Low-D Envelope & Cutoff Refinement, <= max_evals - 2 renders):
      Optimizes nonlinear time-domain articulation (`ampeg_attack`, `ampeg_release`)
      and fine `cutoff_hz` via exact `sfizz_render.exe` evaluations.
    Guardrail:
      Rejects any polish that sharply degrades audio-native CLAP similarity.
    """
    import copy
    from scipy.optimize import minimize
    import diff_biquad as dbq

    seed_name = student_cfg["seed_instrument"]
    opt_dir = os.path.join(run_root, "_tr_polish")
    os.makedirs(opt_dir, exist_ok=True)

    student_vec = sm.encode_params(student_cfg["sfz"], seed_name)
    sustained_seeds = {"violin", "strings_ensemble", "flute", "saxophone", "trumpet", "organ"}
    env_params = ["ampeg_release", "ampeg_attack", "cutoff_hz"] if seed_name in sustained_seeds else ["ampeg_release", "cutoff_hz", "eq2_db"]
    env_indices = [sm.PARAM_NAMES.index(p) for p in env_params]

    def _score_obj(cfg, metrics):
        vec = sm.encode_params(cfg["sfz"], seed_name)
        # Gentle prior regularization on spectral drift so Student prior guides ties without blocking real fixes
        prior_pen = float(np.mean((vec - student_vec) ** 2))
        eq_pen = 0.16 * pe.eq_effort_penalty(cfg["sfz"])
        clip_pen = 40.0 if metrics.get("clipping") else 0.0
        return float(metrics["local_score"]) - eq_pen - float(prior_weight) * prior_pen - clip_pen

    def eval_cfg(cfg, tag, use_clap=False, ev=None):
        b = vcs.compile_and_render(
            song, keyboard, stem, cfg, os.path.join(opt_dir, tag),
            cached_clean_wav=cleaned_wav, cached_events=ev if ev is not None else cached_events,
        )
        m = pe.evaluate_pair(
            cleaned_wav, b["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True,
            use_clap=use_clap, seed_instrument=seed_name,
        )
        return b, m, _score_obj(b["config"], m)

    init_b, init_m, init_obj = eval_cfg(copy.deepcopy(student_cfg), "init", use_clap=False)
    best_b, best_m, best_obj = init_b, init_m, init_obj
    cached_ev = cached_events or init_b.get("events")

    def _is_better(cand_m, cand_obj):
        if best_m.get("clipping") and not cand_m.get("clipping"):
            return True
        if cand_m.get("clipping"):
            return False
        return cand_obj > best_obj

    # Pre-load normalized active reference slice once for exact diff_biquad alignment
    sr_eval = 22050
    y_ref = pe._load_active_slice(cleaned_wav, sr=sr_eval, max_sec=5.0)
    if seed_name in ("flute", "violin"):
        y_ref = pe._eval_hpf(y_ref, sr_eval, cutoff_hz=120.0)
    y_ref = pe._normalize_rms(y_ref)

    def _load_eval_cand(wav_path):
        yc = pe._normalize_rms(pe._load_cand_aligned(wav_path, len(y_ref), sr=sr_eval))
        return pe._apply_neutral_eval_reverb(yc, y_ref, sr=sr_eval)

    # Stage A: 2-pass Differentiable Biquad v11 joint spectral solve
    # (15 DOF: LPF+HPF+veltrack+resonance + 4-band lshelf/peak/peak/hshelf + variable BW + cepstral MFCC!)
    try:
        y_c0 = _load_eval_cand(init_b["audition_wav"])
        mean_vel = float(np.mean([e[3] for e in cached_ev])) if cached_ev else 0.75
        mean_vel = mean_vel / 127.0 if mean_vel > 1.0 else mean_vel

        cfg_p1, _ = dbq.solve_sfz_spectral_params_v11(
            y_ref, y_c0, init_b["config"], sr=sr_eval, mean_vel=mean_vel,
            steps=180, lr=0.075, use_shelves=True, eq_effort_w=0.04,
        )
        b_p1, m_p1, obj_p1 = eval_cfg(cfg_p1, "dbq_0", use_clap=False, ev=cached_ev)
        if _is_better(m_p1, obj_p1):
            best_b, best_m, best_obj = b_p1, m_p1, obj_p1

        # Residual pass 2 starting from best spectral render so far (closes nonlinear/reverb gap)
        y_c1 = _load_eval_cand(best_b["audition_wav"])
        cfg_p2, _ = dbq.solve_sfz_spectral_params_v11(
            y_ref, y_c1, best_b["config"], sr=sr_eval, mean_vel=mean_vel,
            steps=130, lr=0.055, use_shelves=True, eq_effort_w=0.05,
        )
        b_p2, m_p2, obj_p2 = eval_cfg(cfg_p2, "dbq_1", use_clap=False, ev=cached_ev)
        if _is_better(m_p2, obj_p2):
            best_b, best_m, best_obj = b_p2, m_p2, obj_p2
    except Exception:
        # Fallback to analytical auto-EQ if diff_biquad ever encounters an unexpected edge case
        cur_cfg, cur_m = init_b["config"], init_m
        for p_idx in range(2):
            cand_cfg = _analytical_auto_eq(cur_cfg, cur_m)
            b_a, m_a, obj_a = eval_cfg(cand_cfg, f"aeq_{p_idx}", use_clap=False, ev=cached_ev)
            cur_cfg, cur_m = b_a["config"], m_a
            if _is_better(m_a, obj_a):
                best_b, best_m, best_obj = b_a, m_a, obj_a

    eval_counter = {"n": 0}
    best_track = {"b": best_b, "m": best_m, "obj": best_obj}

    # Stage B: Closed-Form Attack & Release Articulation Matching (deterministic, zero wasted evals!)
    try:
        atk_r = float(best_track["m"].get("atk_ref_ms", 0.0))
        atk_c = float(best_track["m"].get("atk_cand_ms", 0.0))
        atk_diff_ms = atk_r - atk_c
        cur_atk = float(best_track["b"]["config"]["sfz"].get("ampeg_attack", 0.003))
        if abs(atk_diff_ms) > 4.0:
            # Closed-form linear-ramp approximation: 10->90% attack delta ≈ 0.8 * ampeg_attack
            atk_candidates = []
            if atk_diff_ms > 4.0:
                a1 = float(np.clip(cur_atk + 0.00095 * atk_diff_ms, 0.001, 0.25))
                a2 = float(np.clip(cur_atk + 0.00145 * atk_diff_ms, 0.001, 0.25))
                atk_candidates = [a1, a2]
            else:
                a1 = float(np.clip(cur_atk + 0.00095 * atk_diff_ms, 0.001, 0.25))
                if abs(a1 - cur_atk) > 0.002:
                    atk_candidates = [a1]
            for ai, a_val in enumerate(atk_candidates):
                cand = copy.deepcopy(best_track["b"]["config"])
                cand["sfz"]["ampeg_attack"] = round(a_val, 5)
                eval_counter["n"] += 1
                b_c, m_c, obj_c = eval_cfg(cand, f"atk_{ai}", use_clap=False, ev=cached_ev)
                if (best_track["m"].get("clipping") and not m_c.get("clipping")) or (not m_c.get("clipping") and obj_c > best_track["obj"]):
                    best_track["b"], best_track["m"], best_track["obj"] = b_c, m_c, obj_c

        # Adaptive release matching (test tighter & longer tail based on sustain ratio)
        cur_rel = float(best_track["b"]["config"]["sfz"].get("ampeg_release", 0.35))
        for ri, mult in enumerate((0.55, 1.75)):
            r_val = float(np.clip(cur_rel * mult, 0.08, 1.4))
            if abs(r_val - cur_rel) < 0.03:
                continue
            cand = copy.deepcopy(best_track["b"]["config"])
            cand["sfz"]["ampeg_release"] = round(r_val, 5)
            eval_counter["n"] += 1
            b_c, m_c, obj_c = eval_cfg(cand, f"rel_{ri}", use_clap=False, ev=cached_ev)
            if (best_track["m"].get("clipping") and not m_c.get("clipping")) or (not m_c.get("clipping") and obj_c > best_track["obj"]):
                best_track["b"], best_track["m"], best_track["obj"] = b_c, m_c, obj_c
    except Exception:
        pass

    # Stage C: Focused local Powell polish on remaining budget (preserves ALL v11 variant & 4-band shelf opcodes!)
    stage_c_evals = max(0, int(max_evals) - 2 - int(eval_counter["n"]))
    if stage_c_evals >= 2:
        anchor_cfg = copy.deepcopy(best_track["b"]["config"])
        c_atk0 = float(anchor_cfg["sfz"]["ampeg_attack"])
        c_rel0 = float(anchor_cfg["sfz"]["ampeg_release"])
        c_cut0 = float(anchor_cfg["sfz"]["cutoff_hz"])
        c_bounds = [
            (max(0.001, c_atk0 * 0.4), min(0.25, max(c_atk0 * 2.2, c_atk0 + 0.035))),
            (max(0.08, c_rel0 * 0.5), min(1.4, c_rel0 * 1.8)),
            (max(550.0, c_cut0 * 0.65), min(16000.0, c_cut0 * 1.5)),
        ]
        x0 = np.array([c_atk0, c_rel0, c_cut0], dtype=np.float64)
        p_used = {"n": 0}

        def powell_obj(x):
            if p_used["n"] >= stage_c_evals:
                return -best_track["obj"]
            cand = copy.deepcopy(anchor_cfg)
            cand["sfz"]["ampeg_attack"] = round(float(np.clip(x[0], c_bounds[0][0], c_bounds[0][1])), 5)
            cand["sfz"]["ampeg_release"] = round(float(np.clip(x[1], c_bounds[1][0], c_bounds[1][1])), 5)
            cand["sfz"]["cutoff_hz"] = round(float(np.clip(x[2], c_bounds[2][0], c_bounds[2][1])), 5)
            tag = f"tr_{p_used['n']:02d}"
            p_used["n"] += 1
            eval_counter["n"] += 1
            b_c, m_c, obj_c = eval_cfg(cand, tag, use_clap=False, ev=cached_ev)
            better = (
                (best_track["m"].get("clipping") and not m_c.get("clipping"))
                or (not m_c.get("clipping") and obj_c > best_track["obj"])
            )
            if better:
                best_track["b"] = b_c
                best_track["m"] = m_c
                best_track["obj"] = obj_c
            return -obj_c

        try:
            minimize(
                powell_obj, x0, method="Powell",
                bounds=c_bounds,
                options={"maxfev": stage_c_evals, "xtol": 0.05, "ftol": 0.35},
            )
        except Exception:
            pass

    final_b = best_track["b"]
    # Final authoritative evaluation with CLAP enabled + perceptual CLAP safeguard
    final_m = pe.evaluate_pair(
        cleaned_wav, final_b["audition_wav"],
        aligned_phrase=True, apply_eval_reverb=True,
        use_clap=True, seed_instrument=seed_name,
    )
    init_m_clap = pe.evaluate_pair(
        cleaned_wav, init_b["audition_wav"],
        aligned_phrase=True, apply_eval_reverb=True,
        use_clap=True, seed_instrument=seed_name,
    )
    clap_init = float(init_m_clap.get("clap_sim") or 0.0)
    clap_final = float(final_m.get("clap_sim") or 0.0)
    # Guardrail: reject polish if CLAP perceptual similarity drops sharply without huge spectral gain
    if (
        final_b is not init_b
        and not init_m_clap.get("clipping")
        and (clap_init - clap_final) > 0.06
        and (float(final_m["local_score"]) - float(init_m_clap["local_score"])) < 8.0
    ):
        final_b, final_m = init_b, init_m_clap

    summary = {
        "before_local_score": float(init_m_clap["local_score"]),
        "after_local_score": float(final_m["local_score"]),
        "delta_local_score": round(float(final_m["local_score"]) - float(init_m_clap["local_score"]), 2),
        "before_clap": round(clap_init, 4),
        "after_clap": round(float(final_m.get("clap_sim") or 0.0), 4),
        "tr_evals": int(eval_counter["n"]) + 2,
        "improved": final_b is not init_b,
    }
    return final_b, final_m, summary


def select_best_seed_variant(song, keyboard, stem, base_cfg, cleaned_wav, run_root,
                             cached_events=None, clap_variant="music", use_mert=True):
    """Physics-aligned Multi-Archetype Seed Variant Selector (deep_v11).

    For any canonical seed family with >= 2 registered sub-archetype SFZs (e.g.,
    `electric_piano`: `rhodes_warm` vs `dx7_bright_fm` vs `ep_bark_vintage`;
    `organ`: `organ_quiet` vs `pipe_cathedral` vs `hammond_jazz`;
    `bass`: `acoustic_upright` vs `electric_finger` vs `synth_sub`;
    `trumpet`: `orchestral_vib` vs `jazz_bright` vs `muted_jazz`),
    runs a fast 1-pass `diff_biquad_v11` spectral equalization on each variant over the
    locked transcribed phrase so every sub-archetype is compared fairly at its true
    timbral potential using `local_score + CLAP-Music + MERT`.
    """
    import copy
    import diff_biquad as dbq

    seed_name = base_cfg["seed_instrument"]
    if not os.path.isfile(vcs.SEED_REGISTRY_PATH):
        return "default", base_cfg, []
    reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
    v_map = reg.get(seed_name, {}).get("variants", {})
    if not isinstance(v_map, dict) or len(v_map) <= 1:
        return "default", base_cfg, []

    v_dir = os.path.join(run_root, "_variant_sel")
    os.makedirs(v_dir, exist_ok=True)
    sr_eval = 22050
    y_ref = pe._load_active_slice(cleaned_wav, sr=sr_eval, max_sec=5.0)
    if seed_name in ("flute", "violin"):
        y_ref = pe._eval_hpf(y_ref, sr_eval, cutoff_hz=120.0)
    y_ref = pe._normalize_rms(y_ref)
    mean_vel = float(np.mean([e[3] for e in cached_events])) if cached_events else 0.75
    mean_vel = mean_vel / 127.0 if mean_vel > 1.0 else mean_vel

    try:
        import clap_scorer as cs
    except Exception:
        cs = None
    try:
        import mert_encoder as me
        ref_mert = me.pooled_embedding(cleaned_wav) if use_mert else None
    except Exception:
        me = None
        ref_mert = None

    best_vname = "default"
    best_cfg = copy.deepcopy(base_cfg)
    best_comb = -1e9
    scores_log = []

    for vname, vinfo in v_map.items():
        try:
            c0 = copy.deepcopy(base_cfg)
            c0["seed_variant"] = vname
            # Use variant's natural attack/release starting point if not default
            if os.path.abspath(vinfo["sfz_path"]) != os.path.abspath(reg[seed_name]["sfz_path"]):
                c0["sfz"]["cutoff_hz"] = float(vinfo.get("default_cutoff_hz", c0["sfz"]["cutoff_hz"]))
                c0["sfz"]["ampeg_attack"] = float(vinfo.get("default_attack", c0["sfz"]["ampeg_attack"]))
                c0["sfz"]["ampeg_release"] = float(vinfo.get("default_release", c0["sfz"]["ampeg_release"]))
                for k_eq in ("eq1_db", "eq2_db", "eq3_db", "eq4_db"):
                    c0["sfz"][k_eq] = 0.0
            b0 = vcs.compile_and_render(
                song, keyboard, stem, c0, os.path.join(v_dir, f"{vname}_0"),
                cached_clean_wav=cleaned_wav, cached_events=cached_events,
            )
            yc0 = pe._normalize_rms(pe._load_cand_aligned(b0["audition_wav"], len(y_ref), sr=sr_eval))
            yc0 = pe._apply_neutral_eval_reverb(yc0, y_ref, sr=sr_eval)
            c1, _ = dbq.solve_sfz_spectral_params_v11(
                y_ref, yc0, b0["config"], sr=sr_eval, mean_vel=mean_vel,
                steps=110, lr=0.075, use_shelves=True, eq_effort_w=0.045,
            )
            b1 = vcs.compile_and_render(
                song, keyboard, stem, c1, os.path.join(v_dir, f"{vname}_1"),
                cached_clean_wav=cleaned_wav, cached_events=cached_events,
            )
            m1 = pe.evaluate_pair(
                cleaned_wav, b1["audition_wav"],
                aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=seed_name,
            )
            clap_m = float(cs.clap_audio_similarity(cleaned_wav, b1["audition_wav"], variant=clap_variant) or 0.0) if cs else 0.0
            mert_s = 0.0
            if me is not None and ref_mert is not None:
                cm = me.pooled_embedding(b1["audition_wav"])
                mert_s = float(np.dot(ref_mert, cm)) if cm is not None else 0.0

            # Combined real-timbre score: exact local_score (already includes eval CLAP) + CLAP-Music + MERT
            # + slight preference for lower EQ strain (naturally matching timbre beats over-EQ'd mismatch!)
            eq_pen = 0.12 * pe.eq_effort_penalty(b1["config"]["sfz"])
            comb = float(m1["local_score"]) + 8.0 * clap_m + 6.0 * mert_s - eq_pen
            if m1.get("clipping"):
                comb -= 40.0
            scores_log.append({
                "variant": vname,
                "local_score": float(m1["local_score"]),
                "audible_score": float(m1.get("audible_score", m1["local_score"])),
                "ltas_mae_db": float(m1["ltas_mae_db"]),
                "mfcc_dist": float(m1["mfcc_dist"]),
                "clap_eval": float(m1.get("clap_sim") or 0.0),
                "clap_music": round(clap_m, 4),
                "mert_sim": round(mert_s, 4),
                "combined": round(comb, 2),
            })
            if comb > best_comb:
                best_comb = comb
                best_vname = vname
                best_cfg = copy.deepcopy(b1["config"])
        except Exception:
            continue

    shutil.rmtree(v_dir, ignore_errors=True)
    return best_vname, best_cfg, scores_log


def deepseek_plan_next(current_cfg, metrics, qwen_critique, history=None, allow_seed_switch=True, allowed_seeds=None):
    """DeepSeek-V4.1-Flash proposes the next bounded VoiceConfig JSON."""
    eng = current_cfg.get("engine", "anchor_sfz")
    seed = current_cfg.get("seed_instrument", "none")
    valid_seeds = sorted(allowed_seeds) if allowed_seeds else sorted(vcs.ALLOWED_SEEDS - {"none"})

    if allow_seed_switch and eng == "seed_sfz" and len(valid_seeds) > 1:
        seed_rule = (
            f"1. Keep 'engine' as '{eng}' and keep 'cleaning' parameters unchanged. "
            f"You MAY switch 'seed_instrument' to any of {valid_seeds} whenever Qwen sets seed_ok=false, "
            "recommends a different seed, or match_score < 6.5; otherwise keep it or refine SFZ params.\n"
        )
    else:
        seed_rule = f"1. Keep 'engine' as '{eng}', 'seed_instrument' as '{seed}', and keep 'cleaning' parameters unchanged.\n"

    hist_block = ""
    if history:
        compact_hist = [
            {
                "iter": h["iter"],
                "seed": h["seed_instrument"],
                "cutoff_hz": h["sfz"]["cutoff_hz"],
                "hpf_hz": h["sfz"].get("hpf_hz", 35.0),
                "eq_freq": [h["sfz"].get("eq1_freq", 110.0), h["sfz"].get("eq2_freq", 750.0), h["sfz"].get("eq3_freq", 4000.0)],
                "eq_db": [h["sfz"]["eq1_db"], h["sfz"]["eq2_db"], h["sfz"]["eq3_db"]],
                "atk": h["sfz"]["ampeg_attack"],
                "rel": h["sfz"]["ampeg_release"],
                "local_score": h["local_score"],
                "match": h["qwen_match_score"],
                "defects": (h.get("defects") or [])[:2],
            }
            for h in history[-3:]
        ]
        hist_block = f"Prior Iteration History (last 3; do not repeat failed settings):\n{json.dumps(compact_hist, indent=2)}\n\n"

    prompt = (
        "You are an expert SFZ & DSP voice-config planner.\n"
        "Given the current VoiceConfig, local spectral/envelope metrics, Qwen's visual critique, and prior iteration history, "
        "propose an improved VoiceConfig JSON to bring the rendered SFZ closer to the reference stem.\n\n"
        f"Current VoiceConfig:\n{json.dumps(current_cfg, indent=2)}\n\n"
        f"{hist_block}"
        f"Allowed Parameter Bounds:\n{json.dumps(vcs.PARAM_BOUNDS, indent=2)}\n\n"
        f"Local DSP Metrics (cand vs ref):\n{json.dumps(metrics, indent=2)}\n\n"
        f"Qwen Critique:\n{json.dumps(qwen_critique, indent=2)}\n\n"
        "Rules:\n"
        + seed_rule
        + "2. Optimize 'sfz' (cutoff_hz, hpf_hz, fil_veltrack, amp_veltrack, ampeg_attack, ampeg_release, "
        "resonance, eq1_freq, eq1_db, eq2_freq, eq2_db, eq3_freq, eq3_db, lfo_vibrato_cents, lfo_vibrato_hz) "
        + ("and 'sampling' (comb_cents, comb_attenuate_db, attack_keep_ms, sustain_len_s) " if eng == "anchor_sfz" else "")
        + "based on band_delta_db and Qwen's advice. Keep lfo_vibrato_cents=0 (seeds already have natural recorded vibrato).\n"
        "3. Keep your internal reasoning brief and output ONLY the complete VoiceConfig JSON object, no markdown or extra text."
    )
    messages = [{"role": "user", "content": prompt}]
    parsed, usage = _call_json_with_retry(DEEPSEEK_MODEL, messages, max_tokens=12288, temperature=0.2)
    parsed["engine"] = eng
    if allow_seed_switch and eng == "seed_sfz":
        cand_seed = parsed.get("seed_instrument", seed)
        if cand_seed not in valid_seeds:
            cand_seed = seed
        parsed["seed_instrument"] = cand_seed
        if isinstance(parsed.get("sfz"), dict):
            parsed["sfz"]["lfo_vibrato_cents"] = 0.0
    else:
        parsed["seed_instrument"] = seed
    clean_cfg, clamped = vcs.validate_and_clamp(parsed)
    return clean_cfg, clamped, usage


def _add_usage(acc, usage):
    if not isinstance(usage, dict):
        return
    acc["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    acc["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    acc["total_tokens"] += int(usage.get("total_tokens", 0) or 0)


def run_teacher_loop(song, keyboard, stem, max_iters=3, apply=False,
                     initial_engine="anchor_sfz", initial_seed="none",
                     initial_cfg=None, until_accepted=True, accept_score=6.5,
                     allow_seed_switch=True, traj_root=None,
                     use_tournament=False, protocol_tag="deep_v5",
                     verified_seed=None, use_local_opt=True, student_probs=None):
    """Execute the closed-loop teacher optimization for one (song, keyboard, stem)."""
    import copy
    slug = tone_paths.song_slug(song)
    kb_ascii = tone_paths.ascii_keyboard(vcs._KB_MAP.get(keyboard, keyboard))
    run_root = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "runs", slug, f"{kb_ascii}_{stem}")
    os.makedirs(run_root, exist_ok=True)

    trajectory = []
    history_summary = []
    best_idx = 0
    best_entry = None
    best_accepted = False
    best_combined_score = -1e9
    converged = False
    api_usage = {
        "qwen_calls": 0,
        "deepseek_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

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
    allowed_seeds = sm.allowed_seeds_for_stem(stem)
    if verified_seed:
        allow_seed_switch = False
        if current_cfg.get("seed_instrument") != verified_seed:
            current_cfg["seed_instrument"] = verified_seed
            if os.path.isfile(vcs.SEED_REGISTRY_PATH):
                reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
                if verified_seed in reg:
                    info = reg[verified_seed]
                    current_cfg["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
                    current_cfg["sfz"]["ampeg_attack"] = info["default_attack"]
                    current_cfg["sfz"]["ampeg_release"] = info["default_release"]
                    current_cfg["sfz"]["lfo_vibrato_cents"] = 0.0
            current_cfg, _ = vcs.validate_and_clamp(current_cfg)

    locked_clean_wav = None
    locked_anchors = None
    locked_target_midi = None
    locked_events = None
    local_opt_before = None
    local_opt_after = None

    if current_cfg.get("engine") == "seed_sfz" and (use_tournament or use_local_opt):
        stem_dir = os.path.join(_cache_env.WORKSPACE, "stems", song)
        clean_rep = vcs.stem_cleaner.clean_stem(
            stem_dir, stem,
            bleed_strength=current_cfg["cleaning"]["bleed_strength"],
            hpss_keep_percussive=current_cfg["cleaning"]["hpss_keep_percussive"],
            mad_thresh=current_cfg["cleaning"]["mad_thresh"],
            out_dir=os.path.join(run_root, "prep", "cleaned"),
            song_name=song,
        )
        locked_clean_wav = clean_rep["cleaned_wav"]
        if (use_tournament or (verified_seed is None and len(allowed_seeds) > 1)) and verified_seed is None:
            pre_events = vcs._transcribe_stem_phrase(locked_clean_wav, stem, current_cfg.get("seed_instrument", "piano"))
            pre_midi = float(np.median([m for _, _, m, _ in pre_events])) if pre_events else None
            t_cfg, t_score, _ = _select_seed_pre_eq(
                song, keyboard, stem, locked_clean_wav, pre_midi, run_root, allowed_seeds,
                cached_events=pre_events, student_probs=student_probs,
            )
            if t_cfg is not None:
                print(f"[pre_eq_seed] {song} | {stem} -> winner={t_cfg['seed_instrument']} score={t_score:.3f}", flush=True)
                current_cfg = t_cfg
        locked_events = vcs._transcribe_stem_phrase(locked_clean_wav, stem, current_cfg.get("seed_instrument", "piano"))
        locked_target_midi = float(np.median([m for _, _, m, _ in locked_events])) if locked_events else None
        if use_local_opt:
            opt_cfg, local_opt_before, local_opt_after = _local_dsp_optimize(
                song, keyboard, stem, current_cfg, locked_clean_wav, locked_target_midi, run_root,
                cached_events=locked_events,
            )
            print(f"[local_opt] {song} | {stem} ({opt_cfg['seed_instrument']}): {local_opt_before:.1f} -> {local_opt_after:.1f}", flush=True)
            current_cfg = opt_cfg

    start_seed = current_cfg.get("seed_instrument", "none")

    for it in range(max_iters):
        iter_dir = os.path.join(run_root, f"iter_{it}")
        print(f"[iter {it}/{max_iters-1}] compiling & rendering {song} | {keyboard} | {stem} (seed={current_cfg.get('seed_instrument')}) ...", flush=True)
        build = vcs.compile_and_render(
            song, keyboard, stem, current_cfg, iter_dir,
            cached_clean_wav=locked_clean_wav,
            cached_anchors=locked_anchors,
            cached_target_midi=locked_target_midi,
            cached_events=locked_events,
        )
        if it == 0:
            locked_clean_wav = build["cleaned_wav"]
            locked_anchors = build["anchors_raw"]
            locked_target_midi = build.get("target_midi")
            if locked_events is None:
                locked_events = build.get("events")
        cur_seed = build["config"].get("seed_instrument")
        metrics = pe.evaluate_pair(
            build["cleaned_wav"], build["audition_wav"],
            aligned_phrase=True, apply_eval_reverb=True, use_clap=True, seed_instrument=cur_seed,
        )

        png_abs_path = os.path.join(iter_dir, "diag_abs.png")
        png_abs_info = pe.render_diagnostic_png(
            build["cleaned_wav"], build["audition_wav"], png_abs_path,
            aligned_phrase=True, apply_eval_reverb=True, seed_instrument=cur_seed,
        )
        print(f"[iter {it}] calling Qwen3.8-Omni-Flash (absolute) ...", flush=True)
        qwen_abs = qwen_critique_absolute(png_abs_path, metrics, build["config"])
        api_usage["qwen_calls"] += 1
        _add_usage(api_usage, qwen_abs.get("_usage"))

        match_score = float(qwen_abs.get("match_score", 0.0) or 0.0)
        seed_ok_flag = True if verified_seed else bool(qwen_abs.get("seed_ok", True))
        clap_val = float(metrics["clap_sim"]) if metrics.get("clap_sim") is not None else 0.0
        is_accepted = seed_ok_flag and (not metrics["clipping"]) and (
            (float(metrics["local_score"]) >= 68.0 and float(metrics["ltas_mae_db"]) <= 3.2 and match_score >= accept_score)
            or (clap_val >= 0.72 and float(metrics["local_score"]) >= 58.0 and match_score >= 5.5)
        )

        if it == 0:
            ab_verdict = None
            qwen_ab = None
            ab_winner = "baseline"
            diag_png_path = png_abs_info["png_path"]
        else:
            png_ab_path = os.path.join(iter_dir, "diag_ab.png")
            png_ab_info = pe.render_diagnostic_png(
                build["cleaned_wav"],
                best_entry["audition_wav"],
                png_ab_path,
                blind_b_wav=build["audition_wav"],
                randomize_order=True,
            )
            mapping = png_ab_info["mapping"]  # {"A": "cand_1"|"cand_2", "B": ...}
            if mapping["A"] == "cand_1":
                m_a, m_b = best_entry["local_metrics"], metrics
            else:
                m_a, m_b = metrics, best_entry["local_metrics"]

            print(f"[iter {it}] calling Qwen3.8-Omni-Flash (blind A/B) ...")
            qwen_ab = qwen_critique_blind_ab(png_ab_path, m_a, m_b)
            api_usage["qwen_calls"] += 1
            _add_usage(api_usage, qwen_ab.get("_usage"))

            pref = str(qwen_ab.get("prefer", "tie")).upper()
            winner_tag = mapping.get(pref, "tie") if pref in ("A", "B") else "tie"
            ab_winner = "best_so_far" if winner_tag == "cand_1" else ("new" if winner_tag == "cand_2" else "tie")
            ab_verdict = {
                "raw_prefer": pref,
                "mapping": mapping,
                "winner": ab_winner,
            }
            diag_png_path = png_ab_info["png_path"]

        combined_score = (
            0.55 * (match_score * 10.0)
            + 0.45 * float(metrics["local_score"])
            + (2.0 if ab_winner == "new" else (-2.0 if ab_winner == "best_so_far" else 0.0))
        )
        if it == 0:
            is_new_best = True
        else:
            is_new_best = (not metrics["clipping"]) and (
                (is_accepted and not best_accepted)
                or ((is_accepted == best_accepted) and (combined_score > best_combined_score))
            )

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
            "diagnostic_png": diag_png_path,
            "diagnostic_abs_png": png_abs_info["png_path"],
            "qwen_critique": qwen_abs,
            "qwen_ab_critique": qwen_ab,
            "ab_verdict": ab_verdict,
            "match_score": round(match_score, 2),
            "accepted": bool(is_accepted),
            "combined_score": round(combined_score, 3),
        }
        trajectory.append(entry)
        history_summary.append({
            "iter": it,
            "seed_instrument": build["config"].get("seed_instrument"),
            "sfz": build["config"].get("sfz"),
            "local_score": metrics["local_score"],
            "band_delta_db": metrics.get("band_delta_db"),
            "qwen_match_score": round(match_score, 2),
            "accepted": bool(is_accepted),
            "defects": qwen_abs.get("defects", []),
            "advice": qwen_abs.get("advice", ""),
        })

        if is_new_best:
            best_idx = it
            best_entry = entry
            best_accepted = is_accepted
            best_combined_score = combined_score

        print(
            f"[iter {it}] match={match_score:.1f}/10 accepted={is_accepted} "
            f"local_score={metrics['local_score']} ltas_mae={metrics['ltas_mae_db']}dB "
            f"ab={ab_winner}",
            flush=True,
        )

        if until_accepted and is_accepted:
            converged = True
            print(f"[CONVERGED at iter {it}] match_score={match_score:.1f} local_score={metrics['local_score']}", flush=True)
            break

        if it + 1 < max_iters:
            print(f"[iter {it}] calling DeepSeek-V4.1-Flash to plan iter {it+1} ...", flush=True)
            next_cfg, _next_clamped, ds_usage = deepseek_plan_next(
                best_entry["config"],
                best_entry["local_metrics"],
                qwen_abs,
                history=history_summary,
                allow_seed_switch=allow_seed_switch,
                allowed_seeds=allowed_seeds,
            )
            # Forced Qwen Seed Follow-Up: test Qwen's recommended_seed if seed_ok=False
            rec_seed = qwen_abs.get("recommended_seed")
            if (
                allow_seed_switch
                and qwen_abs.get("seed_ok") is False
                and rec_seed in allowed_seeds
                and next_cfg.get("seed_instrument") != rec_seed
            ):
                next_cfg["seed_instrument"] = rec_seed
                if os.path.isfile(vcs.SEED_REGISTRY_PATH):
                    reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
                    if rec_seed in reg:
                        info = reg[rec_seed]
                        next_cfg["sfz"]["cutoff_hz"] = info["default_cutoff_hz"]
                        next_cfg["sfz"]["ampeg_attack"] = info["default_attack"]
                        next_cfg["sfz"]["ampeg_release"] = info["default_release"]
                        next_cfg["sfz"]["lfo_vibrato_cents"] = 0.0
                next_cfg, _ = vcs.validate_and_clamp(next_cfg)

            entry["deepseek_usage"] = ds_usage
            api_usage["deepseek_calls"] += 1
            _add_usage(api_usage, ds_usage)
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

    base_traj_root = traj_root or os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories")
    traj_dir = os.path.join(base_traj_root, slug)
    os.makedirs(traj_dir, exist_ok=True)
    traj_path = os.path.join(traj_dir, f"{kb_ascii}_{stem}_trajectory.json")

    end_seed = best_entry["config"].get("seed_instrument", "none")
    summary = {
        "protocol": protocol_tag,
        "song": song,
        "keyboard": keyboard,
        "stem": stem,
        "converged": converged,
        "n_iters_run": len(trajectory),
        "winner_idx": best_idx,
        "iter0_match_score": trajectory[0]["match_score"],
        "best_match_score": best_entry["match_score"],
        "iter0_local_score": trajectory[0]["local_metrics"]["local_score"],
        "best_local_score": best_entry["local_metrics"]["local_score"],
        "seed_switched": bool(start_seed != end_seed),
        "start_seed": start_seed,
        "best_seed": end_seed,
        "verified_seed": verified_seed,
        "local_opt_before_score": local_opt_before,
        "local_opt_after_score": local_opt_after,
        "api_usage": api_usage,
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
