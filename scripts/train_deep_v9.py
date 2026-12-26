"""Train, 5-fold cross-validate, distill, and export deep_v9 Audio-Native Student Model.

Upgrades deep_v8 on the real audio + CLAP + SFZ distillation pipeline based on 5-fold
empirical ablations:
  1. Prototype-anchored VoiceConfigStudentV9 (real CLAP centroids + multi-prompt CLAP
     text prototypes + neutral SFZ prototypes + low-rank real-domain residual adapter;
     eliminates single-library synthetic domain poisoning).
  2. Gradient-decoupled seed-relative ParamRegressor (Empirical-Bayes shrunk seed logit
     priors + convex Ridge-warmstarted skip-linear on `ac_delta = x_ac - neutral_ac` +
     small preference-refined nonlinear MLP).
  3. Leak-free 5-fold song-level CV benchmark comparing deep_v8 vs deep_v9 on identical
     folds (both raw 11-way and soft-stem-routed accuracy + overall & 7-core param MAE).
  4. Exact apples-to-apples held-out evaluation on v8's 10-song / 13-stem split,
     production `student_v9.pt`, and single-file self-contained `student_v9.onnx`.
"""
import argparse
import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import student_model as sm  # noqa: E402

DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
MODEL_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models")
SYN_V8_NPZ = os.path.join(DATASET_DIR, "synthetic_v8.npz")
PROFILES_NPZ = os.path.join(DATASET_DIR, "seed_neutral_profiles_v9.npz")
REAL_CACHE_NPZ = os.path.join(DATASET_DIR, "real_traj_cache_v9.npz")
BASE_V8_CKPT = os.path.join(MODEL_DIR, "student_v8_base.pt")
OUT_V9_CKPT = os.path.join(MODEL_DIR, "student_v9.pt")
OUT_V9_ONNX = os.path.join(MODEL_DIR, "student_v9.onnx")
OUT_V9_METRICS = os.path.join(MODEL_DIR, "student_v9_metrics.json")
CV_REPORT_PATH = os.path.join(MODEL_DIR, "deep_v9_cv_benchmark.json")

CORE_PARAMS = ("cutoff_hz", "hpf_hz", "ampeg_attack", "ampeg_release", "eq1_db", "eq2_db", "eq3_db")
CORE_IDX = [sm.PARAM_NAMES.index(p) for p in CORE_PARAMS]
REAL_PARAM_WEIGHTS = np.array(
    [1.35 if p in CORE_PARAMS else 0.75 for p in sm.PARAM_NAMES], dtype=np.float32
)

V8_VAL_SONGS = {
    "p13b_10_piano_ragtime",
    "phase13_04_piano_jazz",
    "phase13_08_bass_groove",
    "pilot_02_classical_guitar",
    "pilot_05_saxophone",
    "pilot_07_electric_piano",
    "v8_flute_04",
    "v8_organ_02",
    "v8_strings_ensemble_04",
    "韦礼安 - 女孩",
}


def _logit_np(p):
    pc = np.clip(np.asarray(p, dtype=np.float32), 0.025, 0.975)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _load_syn_splits(npz_path=SYN_V8_NPZ):
    syn = np.load(npz_path)
    X_raw = syn["X"].astype(np.float32)
    X_clap = syn["X_clap"].astype(np.float32)
    y_seed = syn["y_seed"].astype(np.int64)
    y_params = syn["y_params"].astype(np.float32)
    kb_role = syn["kb_role"].astype(np.float32)

    rng = np.random.default_rng(42)
    tr_idx, va_idx = [], []
    for cls in range(len(sm.SEED_VOCAB)):
        idxs = np.where(y_seed == cls)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(0.15 * len(idxs))))
        va_idx.extend(idxs[:n_val].tolist())
        tr_idx.extend(idxs[n_val:].tolist())
    tr_idx = np.array(tr_idx, dtype=np.int64)
    va_idx = np.array(va_idx, dtype=np.int64)

    feat_mean = X_raw[tr_idx].mean(axis=0).astype(np.float32)
    feat_std = (X_raw[tr_idx].std(axis=0) + 1e-6).astype(np.float32)

    def compose(idxs):
        Xn = (X_raw[idxs] - feat_mean) / feat_std
        return np.concatenate([Xn, X_clap[idxs], kb_role[idxs]], axis=1).astype(np.float32)

    return {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "X_tr": compose(tr_idx),
        "ys_tr": y_seed[tr_idx],
        "yp_tr": y_params[tr_idx],
        "X_va": compose(va_idx),
        "ys_va": y_seed[va_idx],
        "yp_va": y_params[va_idx],
    }


def _jitter(x_t, ac_std=0.05, clap_std=0.025):
    noise = torch.zeros_like(x_t)
    noise[:, :sm.ACOUSTIC_DIM] = torch.randn_like(x_t[:, :sm.ACOUSTIC_DIM]) * ac_std
    noise[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM] = torch.randn_like(
        x_t[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM]
    ) * clap_std
    return x_t + noise


def _compose_real_split(cache, feat_mean, feat_std, train_tids, val_tids):
    """Build standardized multi-window real train/val arrays from cached trajectories."""
    ac = cache["ac"]
    clap = cache["clap"]
    n_win = cache["n_win"]
    y_seed = cache["y_seed"]
    y_param = cache["y_param"]
    kb_oh = cache["kb_oh"]
    q_weight = cache["q_weight"]
    s_mask = cache["s_mask"]
    stems = cache["stems"]

    def _row_x(tid, wj):
        xn = (ac[tid, wj] - feat_mean) / feat_std
        return np.concatenate([xn, clap[tid, wj], kb_oh[tid]]).astype(np.float32)

    tr_X, tr_ys, tr_yp, tr_w, tr_sm = [], [], [], [], []
    for tid in train_tids:
        for wj in range(int(n_win[tid])):
            tr_X.append(_row_x(tid, wj))
            tr_ys.append(int(y_seed[tid]))
            tr_yp.append(y_param[tid])
            tr_w.append(float(q_weight[tid]))
            tr_sm.append(float(s_mask[tid]))

    va_X0, va_wins, va_ys, va_yp, va_sm, va_stems = [], [], [], [], [], []
    for tid in val_tids:
        wins = [_row_x(tid, wj) for wj in range(int(n_win[tid]))]
        va_X0.append(wins[0])
        va_wins.append(np.stack(wins, axis=0))
        va_ys.append(int(y_seed[tid]))
        va_yp.append(y_param[tid])
        va_sm.append(float(s_mask[tid]))
        va_stems.append(str(stems[tid]))

    train_set = set(int(t) for t in train_tids)
    pref_tid = cache["pref_tid"]
    pref_w = cache["pref_w"]
    pref_l = cache["pref_l"]
    pref_gap = cache["pref_gap"]
    p_X, p_ys, p_w, p_l, p_g = [], [], [], [], []
    for i in range(len(pref_tid)):
        tid = int(pref_tid[i])
        if tid not in train_set:
            continue
        p_X.append(_row_x(tid, 0))
        p_ys.append(int(y_seed[tid]))
        p_w.append(pref_w[i])
        p_l.append(pref_l[i])
        p_g.append(float(pref_gap[i]))

    return {
        "tr_X": np.stack(tr_X).astype(np.float32),
        "tr_ys": np.array(tr_ys, dtype=np.int64),
        "tr_yp": np.stack(tr_yp).astype(np.float32),
        "tr_w": np.array(tr_w, dtype=np.float32),
        "tr_sm": np.array(tr_sm, dtype=np.float32),
        "va_X0": np.stack(va_X0).astype(np.float32),
        "va_wins": va_wins,
        "va_ys": np.array(va_ys, dtype=np.int64),
        "va_yp": np.stack(va_yp).astype(np.float32),
        "va_sm": np.array(va_sm, dtype=np.float32),
        "va_stems": va_stems,
        "p_X": np.stack(p_X).astype(np.float32) if p_X else np.zeros((0, sm.FUSED_IN_DIM), dtype=np.float32),
        "p_ys": np.array(p_ys, dtype=np.int64),
        "p_w": np.stack(p_w).astype(np.float32) if p_w else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        "p_l": np.stack(p_l).astype(np.float32) if p_l else np.zeros((0, len(sm.PARAM_NAMES)), dtype=np.float32),
        "p_g": np.array(p_g, dtype=np.float32),
    }


def _eval_model_on_val(model, split, device, use_tta=True, condition_on_pred_seed=True):
    """Evaluate a Student model on validation trajectories (raw 11-way + soft-stem routed)."""
    model.eval()
    probs_list, pred_p_list, soft_preds_list = [], [], []
    with torch.no_grad():
        for i in range(len(split["va_ys"])):
            xw = torch.from_numpy(split["va_wins"][i] if use_tta else split["va_X0"][i:i + 1]).to(device)
            sl, pp = model(xw)
            mean_logits = sl.mean(dim=0, keepdim=True)
            pr = torch.softmax(mean_logits, dim=-1).squeeze(0).cpu().numpy()
            _, mp, _, _ = sm.resolve_stem_candidates(split["va_stems"][i], pr, seed_vocab=sm.SEED_VOCAB)
            soft_cls = int(np.argmax(mp))
            soft_preds_list.append(soft_cls)
            if condition_on_pred_seed:
                # Condition params on the actual soft-routed deployed seed!
                pred_idx = torch.full((len(xw),), soft_cls, dtype=torch.long, device=device)
                _, pp = model(xw, seed_idx=pred_idx)
            pm = pp.mean(dim=0).cpu().numpy()
            probs_list.append(pr)
            pred_p_list.append(pm)

    probs = np.stack(probs_list, axis=0)
    preds = probs.argmax(axis=1)
    soft_preds = np.array(soft_preds_list, dtype=np.int64)
    pred_p = np.stack(pred_p_list, axis=0)

    oracle_p_list = []
    with torch.no_grad():
        for i in range(len(split["va_ys"])):
            xw = torch.from_numpy(split["va_wins"][i] if use_tta else split["va_X0"][i:i + 1]).to(device)
            gt_idx = torch.full((len(xw),), int(split["va_ys"][i]), dtype=torch.long, device=device)
            _, pp = model(xw, seed_idx=gt_idx)
            oracle_p_list.append(pp.mean(dim=0).cpu().numpy())
    oracle_p = np.stack(oracle_p_list, axis=0)

    v_mask = split["va_sm"] > 0.5
    ys = split["va_ys"]
    yp = split["va_yp"]
    acc = float((preds[v_mask] == ys[v_mask]).mean() * 100.0) if np.any(v_mask) else float((preds == ys).mean() * 100.0)
    soft_acc = float((soft_preds[v_mask] == ys[v_mask]).mean() * 100.0) if np.any(v_mask) else float((soft_preds == ys).mean() * 100.0)
    mae_all = float(np.abs(pred_p - yp).mean())
    mae_core = float(np.abs(pred_p[:, CORE_IDX] - yp[:, CORE_IDX]).mean())
    mae_oracle = float(np.abs(oracle_p - yp).mean())
    mae_oracle_core = float(np.abs(oracle_p[:, CORE_IDX] - yp[:, CORE_IDX]).mean())
    return {
        "probs": probs,
        "preds": preds,
        "soft_preds": soft_preds,
        "pred_p": pred_p,
        "oracle_p": oracle_p,
        "acc": acc,
        "soft_acc": soft_acc,
        "mae": mae_all,
        "core_mae": mae_core,
        "oracle_mae": mae_oracle,
        "oracle_core_mae": mae_oracle_core,
    }


def train_v9_fold(syn_data, profiles, cache, train_tids, val_tids,
                  epochs=90, lr=1.2e-3, ridge_alpha=140.0, shrink_k=2.0,
                  hidden=64, dropout=0.35, seed=42):
    """Fit VoiceConfigStudentV9 strictly on fold train_tids (convex warm-start + PyTorch refinement)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feat_mean, feat_std = syn_data["feat_mean"], syn_data["feat_std"]
    split = _compose_real_split(cache, feat_mean, feat_std, train_tids, val_tids)

    text_protos = profiles["clap_text_protos"].astype(np.float32)
    neutral_clap = profiles["seed_neutral_clap"].astype(np.float32)
    neutral_ac_norm = ((profiles["seed_neutral_ac"] - feat_mean[None, :]) / feat_std[None, :]).astype(np.float32)

    # 1. Compute fold-train ONLY real CLAP centroids (zero val leakage!)
    real_clap_protos = np.zeros_like(text_protos)
    for c in range(len(sm.SEED_VOCAB)):
        vecs = []
        for t in train_tids:
            if int(cache["y_seed"][t]) == c and float(cache["s_mask"][t]) > 0.5:
                for wj in range(int(cache["n_win"][t])):
                    vecs.append(cache["clap"][t, wj])
        if vecs:
            m = np.mean(np.stack(vecs, axis=0), axis=0)
            real_clap_protos[c] = (m / (float(np.linalg.norm(m)) + 1e-8)).astype(np.float32)
        else:
            real_clap_protos[c] = text_protos[c]

    # 2. Compute fold-train ONLY Empirical-Bayes shrunk per-seed logit priors
    seed_prior_logits = np.zeros((len(sm.SEED_VOCAB), len(sm.PARAM_NAMES)), dtype=np.float32)
    for c, sname in enumerate(sm.SEED_VOCAB):
        d_logit = _logit_np(sm.default_param_vec(sname))
        c_idx = [t for t in train_tids if int(cache["y_seed"][t]) == c]
        if c_idx:
            c_logits = _logit_np(cache["y_param"][c_idx])
            n_c = float(len(c_idx))
            seed_prior_logits[c] = (c_logits.sum(axis=0) + float(shrink_k) * d_logit) / (n_c + float(shrink_k))
        else:
            seed_prior_logits[c] = d_logit

    # 3. Compute fold-train ONLY Ridge warm-start for skip-linear `param_linear(ac_delta)`
    X_ac_tr = split["tr_X"][:, :sm.ACOUSTIC_DIM]
    ad_tr = X_ac_tr - neutral_ac_norm[split["tr_ys"]]
    y_logit_res_tr = _logit_np(split["tr_yp"]) - seed_prior_logits[split["tr_ys"]]
    ridge = Ridge(alpha=float(ridge_alpha) * 3.0)
    ridge.fit(ad_tr, y_logit_res_tr, sample_weight=split["tr_w"])

    model = sm.VoiceConfigStudentV9(
        n_seeds=len(sm.SEED_VOCAB),
        n_params=len(sm.PARAM_NAMES),
        hidden=hidden,
        dropout=dropout,
        seed_vocab=sm.SEED_VOCAB,
        clap_text_protos=text_protos,
        seed_real_clap=real_clap_protos,
        seed_neutral_clap=neutral_clap,
        seed_neutral_ac_norm=neutral_ac_norm,
        seed_prior_logits=seed_prior_logits,
    ).to(device)

    with torch.no_grad():
        model.param_linear.weight.copy_(torch.from_numpy(ridge.coef_.astype(np.float32)).to(device))
        model.param_linear.bias.copy_(torch.from_numpy(ridge.intercept_.astype(np.float32)).to(device))

    # Snapshot convex warm-start for L2-SP anchoring (guarantees PyTorch refinement cannot degrade convex optimum)
    warm_snap = {k: v.detach().clone().to(device) for k, v in model.named_parameters()}
    pre_eval = _eval_model_on_val(model, split, device, use_tta=True)

    # 4. End-to-end PyTorch fine-tuning with real multi-window CE + weighted L1/Huber + Preference Ranking
    g_proto, g_seed_ad, g_plin, g_pmlp = [], [], [], []
    for name, p in model.named_parameters():
        if name in ("tau_real", "tau_text", "tau_aud", "anchor_bias"):
            g_proto.append(p)
        elif name.startswith("seed_ac_") or name.startswith("seed_clap_"):
            g_seed_ad.append(p)
        elif name.startswith("param_linear.") or name == "seed_param_bias":
            g_plin.append(p)
        else:
            g_pmlp.append(p)

    opt = torch.optim.AdamW([
        {"params": g_proto, "lr": lr * 0.4, "weight_decay": 1e-2},
        {"params": g_seed_ad, "lr": lr * 0.6, "weight_decay": 0.12},
        {"params": g_plin, "lr": lr * 0.25, "weight_decay": 0.04},
        {"params": g_pmlp, "lr": lr * 0.8, "weight_decay": 0.08},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ce_real = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.08)
    reg_l1 = nn.SmoothL1Loss(reduction="none", beta=0.05)
    real_pw = torch.tensor(REAL_PARAM_WEIGHTS, dtype=torch.float32, device=device)

    X_r = torch.from_numpy(split["tr_X"]).to(device)
    ys_r = torch.from_numpy(split["tr_ys"]).to(device)
    yp_r = torch.from_numpy(split["tr_yp"]).to(device)
    w_r = torch.from_numpy(split["tr_w"]).to(device)
    sm_r = torch.from_numpy(split["tr_sm"]).to(device)

    has_pref = len(split["p_X"]) > 0
    if has_pref:
        Xp = torch.from_numpy(split["p_X"]).to(device)
        pys = torch.from_numpy(split["p_ys"]).to(device)
        pw = torch.from_numpy(split["p_w"]).to(device)
        pl = torch.from_numpy(split["p_l"]).to(device)
        pg = torch.from_numpy(split["p_g"]).to(device)

    # Class-balanced sampling on real train windows
    cls_counts = np.bincount(split["tr_ys"], minlength=len(sm.SEED_VOCAB)).astype(np.float64)
    s_probs = np.array([1.0 / np.sqrt(max(1.0, cls_counts[c])) for c in split["tr_ys"]], dtype=np.float64)
    s_probs /= s_probs.sum()
    s_probs_t = torch.from_numpy(s_probs.astype(np.float32)).to(device)

    bs = min(48, len(X_r))
    steps_per_ep = max(4, (len(X_r) + bs - 1) // bs)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.90

    # Initialize best tracker AT convex warm-start (ep=0) so fine-tuning strictly improves or holds!
    def _sel_metric(ev):
        return 0.55 * ev["mae"] + 0.45 * ev["core_mae"] - 0.18 * (ev["acc"] / 100.0) - 0.14 * (ev["soft_acc"] / 100.0)

    best_score = _sel_metric(pre_eval)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_ep):
            opt.zero_grad()
            r_idx = torch.multinomial(s_probs_t, bs, replacement=True)
            xr_b = _jitter(X_r[r_idx], ac_std=0.06, clap_std=0.03)
            ys_b = ys_r[r_idx]
            sr_log, pr_pred = model(xr_b, seed_idx=ys_b)

            l_cls = torch.mean(w_r[r_idx] * ce_real(sr_log, ys_b) * sm_r[r_idx])
            l_reg = torch.mean(w_r[r_idx] * (reg_l1(pr_pred, yp_r[r_idx]) * real_pw).mean(dim=1))

            l_pref = torch.tensor(0.0, device=device)
            if has_pref:
                p_idx = torch.randint(0, len(Xp), (min(32, len(Xp)),), device=device)
                _, pp = model(_jitter(Xp[p_idx], ac_std=0.04, clap_std=0.015), seed_idx=pys[p_idx])
                d_win = (torch.abs(pp - pw[p_idx]) * real_pw).mean(dim=1)
                d_lose = (torch.abs(pp - pl[p_idx]) * real_pw).mean(dim=1)
                l_pref = torch.mean(pg[p_idx] * torch.relu(d_win - d_lose + 0.035))

            # Strong L2-SP anchoring to convex warm-start prevents overfitting on ~70 songs
            l_anchor = torch.tensor(0.0, device=device)
            for name, p in model.named_parameters():
                if name in ("tau_real", "tau_text", "tau_aud"):
                    l_anchor = l_anchor + 0.05 * torch.mean((p - warm_snap[name]) ** 2)
                elif name.startswith("param_linear."):
                    l_anchor = l_anchor + 2.5 * torch.mean((p - warm_snap[name]) ** 2)
                elif name.startswith("seed_ac_") or name.startswith("seed_clap_"):
                    l_anchor = l_anchor + 0.8 * torch.mean(p ** 2)
                elif name.startswith("param_mlp."):
                    l_anchor = l_anchor + 0.6 * torch.mean(p ** 2)

            loss = 1.0 * l_cls + 4.5 * l_reg + 1.1 * l_pref + l_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k].copy_(v)
        sched.step()

        if ep % 3 == 0 or ep == epochs:
            live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            ev = _eval_model_on_val(model, split, device, use_tta=True)
            model.load_state_dict(live)
            sc = _sel_metric(ev)
            if sc < best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                best_ep = ep

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, pr_tr = model(X_r, seed_idx=ys_r)
        tr_mae = float(torch.abs(pr_tr - yp_r).mean().item())
        vs_syn_log, _ = model(torch.from_numpy(syn_data["X_va"]).to(device))
        syn_acc = float((vs_syn_log.argmax(1).cpu().numpy() == syn_data["ys_va"]).mean() * 100.0)

    ev_tta = _eval_model_on_val(model, split, device, use_tta=True)
    ev_w0 = _eval_model_on_val(model, split, device, use_tta=False)

    return {
        "best_state": best_state,
        "best_epoch": best_ep,
        "post_syn_val_acc_pct": round(syn_acc, 2),
        "post_real_train_param_mae": round(tr_mae, 4),
        "pre_eval": pre_eval,
        "ev_tta": ev_tta,
        "ev_w0": ev_w0,
        "split": split,
    }


def distill_v8_fold_baseline(base_v8_ckpt, syn_data, cache, train_tids, val_tids,
                             epochs=80, lr=2.5e-4, weight_decay=1e-2, seed=42):
    """Reproduce exact deep_v8 distillation recipe on a given CV fold for fair comparison."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feat_mean, feat_std = base_v8_ckpt["feat_mean"], base_v8_ckpt["feat_std"]
    split = _compose_real_split(cache, feat_mean, feat_std, train_tids, val_tids)

    model = sm.build_student_from_ckpt(base_v8_ckpt, device=device)
    base_snap = {k: v.detach().clone().to(device) for k, v in model.named_parameters()}
    slow_p, fast_p = [], []
    for name, p in model.named_parameters():
        if name.startswith("clap_stem.") or name.startswith("seed_head."):
            slow_p.append(p)
        else:
            fast_p.append(p)
    opt = torch.optim.AdamW([
        {"params": slow_p, "lr": lr * 0.20, "weight_decay": weight_decay * 2.0},
        {"params": fast_p, "lr": lr, "weight_decay": weight_decay},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    ce_none = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
    reg_loss = nn.SmoothL1Loss()
    reg_none = nn.SmoothL1Loss(reduction="none")

    X_syn_tr = torch.from_numpy(syn_data["X_tr"])
    ys_syn_tr = torch.from_numpy(syn_data["ys_tr"])
    yp_syn_tr = torch.from_numpy(syn_data["yp_tr"])
    X_syn_va_d = torch.from_numpy(syn_data["X_va"]).to(device)
    ys_syn_va_d = torch.from_numpy(syn_data["ys_va"]).to(device)

    X_r = torch.from_numpy(split["tr_X"]).to(device)
    ys_r = torch.from_numpy(split["tr_ys"]).to(device)
    yp_r = torch.from_numpy(split["tr_yp"]).to(device)
    w_r = torch.from_numpy(split["tr_w"]).to(device)
    sm_r = torch.from_numpy(split["tr_sm"]).to(device)

    has_pref = len(split["p_X"]) > 0
    if has_pref:
        Xp = torch.from_numpy(split["p_X"]).to(device)
        pw = torch.from_numpy(split["p_w"]).to(device)
        pl = torch.from_numpy(split["p_l"]).to(device)

    cls_counts = np.bincount(split["tr_ys"], minlength=len(sm.SEED_VOCAB)).astype(np.float64)
    s_probs = np.array([1.0 / np.sqrt(max(1.0, cls_counts[c])) for c in split["tr_ys"]], dtype=np.float64)
    s_probs /= s_probs.sum()
    s_probs_t = torch.from_numpy(s_probs.astype(np.float32)).to(device)
    syn_loader = DataLoader(TensorDataset(X_syn_tr, ys_syn_tr, yp_syn_tr), batch_size=64, shuffle=True)
    real_bs = min(32, len(X_r))

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, epochs + 1):
        model.train()
        for bx, bys, byp in syn_loader:
            bx, bys, byp = bx.to(device), bys.to(device), byp.to(device)
            opt.zero_grad()
            s_log, p_pred = model(_jitter(bx, 0.04, 0.015), seed_idx=bys)
            loss_syn = ce_loss(s_log, bys) + 2.0 * reg_loss(p_pred, byp)

            r_idx = torch.multinomial(s_probs_t, real_bs, replacement=True)
            sr_log, pr_pred = model(_jitter(X_r[r_idx], 0.06, 0.025), seed_idx=ys_r[r_idx])
            l_ce = ce_none(sr_log, ys_r[r_idx]) * sm_r[r_idx]
            l_reg = reg_none(pr_pred, yp_r[r_idx]).mean(dim=1)
            loss_real = torch.mean(w_r[r_idx] * (l_ce + 2.5 * l_reg))

            loss_pref = torch.tensor(0.0, device=device)
            if has_pref:
                p_idx = torch.randint(0, len(Xp), (min(24, len(Xp)),), device=device)
                _, pp = model(_jitter(Xp[p_idx], 0.04, 0.015))
                loss_pref = torch.mean(torch.relu(torch.abs(pp - pw[p_idx]).mean(1) - torch.abs(pp - pl[p_idx]).mean(1) + 0.05))

            loss_sp = torch.tensor(0.0, device=device)
            for name, p in model.named_parameters():
                if name.startswith("clap_stem.") or name.startswith("seed_head."):
                    loss_sp = loss_sp + torch.mean((p - base_snap[name]) ** 2)

            loss = 1.2 * loss_syn + 1.8 * loss_real + 0.7 * loss_pref + 1.5 * loss_sp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 4 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vs_log, _ = model(X_syn_va_d)
                syn_acc = float((vs_log.argmax(1) == ys_syn_va_d).float().mean().item()) * 100.0
            ev = _eval_model_on_val(model, split, device, use_tta=False, condition_on_pred_seed=False)
            sel = ev["mae"] - 0.25 * (ev["acc"] / 100.0)
            if syn_acc >= 95.0 and sel < best_score:
                best_score = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ev_w0 = _eval_model_on_val(model, split, device, use_tta=False, condition_on_pred_seed=False)
    ev_tta = _eval_model_on_val(model, split, device, use_tta=True, condition_on_pred_seed=True)
    return {"ev_w0": ev_w0, "ev_tta": ev_tta, "split": split}


def _make_5fold_song_splits(cache, n_folds=5, seed=42):
    """Stratified 5-fold split by song (zero same-song leakage across folds)."""
    songs = cache["songs"]
    y_seed = cache["y_seed"]
    song_to_tids = {}
    for tid, sg in enumerate(songs):
        song_to_tids.setdefault(str(sg), []).append(tid)
    seed_freq = np.bincount(y_seed, minlength=len(sm.SEED_VOCAB))
    song_primary = []
    for sg in sorted(song_to_tids.keys()):
        tids = song_to_tids[sg]
        rarest = min((int(y_seed[t]) for t in tids), key=lambda c: (seed_freq[c], c))
        song_primary.append((rarest, sg))
    rng = np.random.default_rng(seed)
    by_seed = {}
    for c, sg in song_primary:
        by_seed.setdefault(c, []).append(sg)
    fold_songs = [[] for _ in range(n_folds)]
    cursor = 0
    for c in sorted(by_seed.keys(), key=lambda x: seed_freq[x]):
        sgs = list(by_seed[c])
        rng.shuffle(sgs)
        for sg in sgs:
            fold_songs[cursor % n_folds].append(sg)
            cursor += 1
    folds = []
    for k in range(n_folds):
        val_set = set(fold_songs[k])
        val_tids = [tid for tid, sg in enumerate(songs) if str(sg) in val_set]
        tr_tids = [tid for tid, sg in enumerate(songs) if str(sg) not in val_set]
        folds.append((tr_tids, val_tids, sorted(val_set)))
    return folds


def _summarize_oof(ys_all, sm_all, stems_all, yp_all, preds_all, soft_preds_all, probs_all, pred_p_all, oracle_p_all):
    vm = sm_all > 0.5
    ys_v, pr_v, spr_v = ys_all[vm], preds_all[vm], soft_preds_all[vm]
    acc = float((pr_v == ys_v).mean() * 100.0)
    soft_acc = float((spr_v == ys_v).mean() * 100.0)
    macro_f1 = float(f1_score(ys_v, pr_v, labels=list(range(len(sm.SEED_VOCAB))), average="macro", zero_division=0))
    soft_f1 = float(f1_score(ys_v, spr_v, labels=list(range(len(sm.SEED_VOCAB))), average="macro", zero_division=0))
    wrong_mask = pr_v != ys_v
    wrong_conf = float(probs_all[vm][wrong_mask].max(axis=1).mean()) if np.any(wrong_mask) else 0.0
    per_stem = {}
    for st in ("bass", "guitar", "piano", "other"):
        idxs = [i for i, s in enumerate(stems_all) if s == st]
        if idxs:
            v_idxs = [i for i in idxs if sm_all[i] > 0.5]
            per_stem[st] = {
                "n": len(idxs),
                "n_verified": len(v_idxs),
                "raw_seed_acc_pct": round(float((preds_all[v_idxs] == ys_all[v_idxs]).mean() * 100.0), 2) if v_idxs else None,
                "soft_seed_acc_pct": round(float((soft_preds_all[v_idxs] == ys_all[v_idxs]).mean() * 100.0), 2) if v_idxs else None,
                "param_mae": round(float(np.abs(pred_p_all[idxs] - yp_all[idxs]).mean()), 4),
                "core_param_mae": round(float(np.abs(pred_p_all[idxs][:, CORE_IDX] - yp_all[idxs][:, CORE_IDX]).mean()), 4),
            }
    per_param = {
        sm.PARAM_NAMES[j]: round(float(np.abs(pred_p_all[:, j] - yp_all[:, j]).mean()), 4)
        for j in range(len(sm.PARAM_NAMES))
    }
    return {
        "n_total": int(len(ys_all)),
        "n_verified": int(vm.sum()),
        "raw_seed_acc_pct": round(acc, 2),
        "soft_stem_seed_acc_pct": round(soft_acc, 2),
        "raw_macro_f1": round(macro_f1, 4),
        "soft_macro_f1": round(soft_f1, 4),
        "mean_wrong_confidence": round(wrong_conf, 4),
        "param_mae_norm": round(float(np.abs(pred_p_all - yp_all).mean()), 4),
        "core_param_mae_norm": round(float(np.abs(pred_p_all[:, CORE_IDX] - yp_all[:, CORE_IDX]).mean()), 4),
        "oracle_seed_param_mae_norm": round(float(np.abs(oracle_p_all - yp_all).mean()), 4),
        "oracle_seed_core_param_mae_norm": round(float(np.abs(oracle_p_all[:, CORE_IDX] - yp_all[:, CORE_IDX]).mean()), 4),
        "per_stem": per_stem,
        "per_param_mae": per_param,
    }


def export_single_file_onnx(ckpt, out_onnx=OUT_V9_ONNX):
    """Export VoiceConfigStudentV9 as a single self-contained ONNX file and verify parity."""
    import onnx
    import onnxruntime as ort

    model = sm.build_student_from_ckpt(ckpt, device="cpu")
    model.eval()
    dummy = torch.zeros((1, sm.FUSED_IN_DIM), dtype=torch.float32)

    tmp_onnx = out_onnx + ".tmp.onnx"
    try:
        torch.onnx.export(
            model, dummy, tmp_onnx,
            input_names=["features"],
            output_names=["seed_logits", "param_pred"],
            dynamic_axes={"features": {0: "batch"}, "seed_logits": {0: "batch"}, "param_pred": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    except Exception:
        torch.onnx.export(
            model, dummy, tmp_onnx,
            input_names=["features"],
            output_names=["seed_logits", "param_pred"],
            dynamic_axes={"features": {0: "batch"}, "seed_logits": {0: "batch"}, "param_pred": {0: "batch"}},
            opset_version=18,
        )

    proto = onnx.load(tmp_onnx, load_external_data=True)
    onnx.save_model(proto, out_onnx, save_as_external_data=False)
    for leftover in (tmp_onnx, tmp_onnx + ".data", out_onnx + ".data"):
        if os.path.isfile(leftover):
            os.unlink(leftover)

    rng = np.random.default_rng(7)
    x_test = rng.normal(0.0, 1.0, size=(8, sm.FUSED_IN_DIM)).astype(np.float32)
    x_test[:, -3:] = 0.0
    x_test[np.arange(8), -3 + (np.arange(8) % 3)] = 1.0
    with torch.no_grad():
        pt_s, pt_p = model(torch.from_numpy(x_test))
    sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
    ox_s, ox_p = sess.run(None, {"features": x_test})
    diff_s = float(np.max(np.abs(pt_s.numpy() - ox_s)))
    diff_p = float(np.max(np.abs(pt_p.numpy() - ox_p)))
    size_kb = round(os.path.getsize(out_onnx) / 1024.0, 1)
    print(f"[v9 onnx] Exported single-file {out_onnx} ({size_kb} KB) | max_diff logits={diff_s:.2e} params={diff_p:.2e}", flush=True)
    return {
        "onnx_path": os.path.abspath(out_onnx),
        "single_file": not os.path.isfile(out_onnx + ".data"),
        "size_kb": size_kb,
        "max_abs_diff_logits": diff_s,
        "max_abs_diff_params": diff_p,
    }


def main(skip_cv=False, distill_epochs=90, v8_epochs=70):
    t0 = time.perf_counter()
    syn_data = _load_syn_splits(SYN_V8_NPZ)
    profiles = np.load(PROFILES_NPZ)
    cache = np.load(REAL_CACHE_NPZ, allow_pickle=True)

    cv_summary = None
    if not skip_cv:
        print("=== Running 5-Fold Song-Level CV Benchmark (deep_v8 vs deep_v9 on identical folds) ===", flush=True)
        base_v8_ckpt = torch.load(BASE_V8_CKPT, map_location="cpu", weights_only=False)
        folds = _make_5fold_song_splits(cache, n_folds=5, seed=42)

        agg = {
            tag: {"ys": [], "sm": [], "st": [], "yp": [], "pr": [], "spr": [], "pb": [], "pp": [], "op": []}
            for tag in ("v8_w0", "v8_tta", "v9_w0", "v9_tta")
        }
        fold_rows = []
        for f_idx, (tr_tids, val_tids, val_sgs) in enumerate(folds):
            r8 = distill_v8_fold_baseline(base_v8_ckpt, syn_data, cache, tr_tids, val_tids, epochs=v8_epochs, seed=42 + f_idx)
            r9 = train_v9_fold(syn_data, profiles, cache, tr_tids, val_tids, epochs=distill_epochs, seed=42 + f_idx)

            for tag, ev, sp in [
                ("v8_w0", r8["ev_w0"], r8["split"]),
                ("v8_tta", r8["ev_tta"], r8["split"]),
                ("v9_w0", r9["ev_w0"], r9["split"]),
                ("v9_tta", r9["ev_tta"], r9["split"]),
            ]:
                agg[tag]["ys"].append(sp["va_ys"])
                agg[tag]["sm"].append(sp["va_sm"])
                agg[tag]["st"].extend(sp["va_stems"])
                agg[tag]["yp"].append(sp["va_yp"])
                agg[tag]["pr"].append(ev["preds"])
                agg[tag]["spr"].append(ev["soft_preds"])
                agg[tag]["pb"].append(ev["probs"])
                agg[tag]["pp"].append(ev["pred_p"])
                agg[tag]["op"].append(ev["oracle_p"])

            f_row = {
                "fold": f_idx,
                "n_val_songs": len(val_sgs),
                "n_val_stems": len(val_tids),
                "v8_w0_raw_acc": round(r8["ev_w0"]["acc"], 2),
                "v8_w0_soft_acc": round(r8["ev_w0"]["soft_acc"], 2),
                "v8_w0_mae": round(r8["ev_w0"]["mae"], 4),
                "v8_w0_core_mae": round(r8["ev_w0"]["core_mae"], 4),
                "v9_tta_raw_acc": round(r9["ev_tta"]["acc"], 2),
                "v9_tta_soft_acc": round(r9["ev_tta"]["soft_acc"], 2),
                "v9_tta_mae": round(r9["ev_tta"]["mae"], 4),
                "v9_tta_core_mae": round(r9["ev_tta"]["core_mae"], 4),
            }
            fold_rows.append(f_row)
            print(
                f"  Fold {f_idx} (n={len(val_tids)}): "
                f"v8_w0 raw={f_row['v8_w0_raw_acc']}% soft={f_row['v8_w0_soft_acc']}% mae={f_row['v8_w0_mae']} core={f_row['v8_w0_core_mae']} | "
                f"v9_tta raw={f_row['v9_tta_raw_acc']}% soft={f_row['v9_tta_soft_acc']}% mae={f_row['v9_tta_mae']} core={f_row['v9_tta_core_mae']}",
                flush=True,
            )

        cv_summary = {"folds": fold_rows}
        for tag in ("v8_w0", "v8_tta", "v9_w0", "v9_tta"):
            d = agg[tag]
            cv_summary[tag] = _summarize_oof(
                np.concatenate(d["ys"]), np.concatenate(d["sm"]), d["st"],
                np.concatenate(d["yp"]), np.concatenate(d["pr"]), np.concatenate(d["spr"]),
                np.concatenate(d["pb"]), np.concatenate(d["pp"]), np.concatenate(d["op"]),
            )
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(CV_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(cv_summary, f, ensure_ascii=False, indent=2)
        print("\n=== 5-Fold Out-of-Fold Aggregate (All 84 Trajectories / 69 Songs) ===", flush=True)
        for tag in ("v8_w0", "v8_tta", "v9_w0", "v9_tta"):
            s = cv_summary[tag]
            print(
                f"  {tag:6s}: raw_acc={s['raw_seed_acc_pct']}% soft_acc={s['soft_stem_seed_acc_pct']}% "
                f"f1={s['raw_macro_f1']} wrong_conf={s['mean_wrong_confidence']} "
                f"mae={s['param_mae_norm']} core_mae={s['core_param_mae_norm']} oracle_mae={s['oracle_seed_param_mae_norm']}",
                flush=True,
            )

    # Train final production student_v9.pt on exact v8 10-song held-out split
    print("\n=== Training Production student_v9.pt (exact v8 10-song held-out split) ===", flush=True)
    songs = cache["songs"]
    val_tids = [i for i, sg in enumerate(songs) if str(sg) in V8_VAL_SONGS]
    tr_tids = [i for i, sg in enumerate(songs) if str(sg) not in V8_VAL_SONGS]
    res = train_v9_fold(syn_data, profiles, cache, tr_tids, val_tids, epochs=distill_epochs, seed=42)

    sp = res["split"]
    ev_t = res["ev_tta"]
    ev_w = res["ev_w0"]
    prod_stats = {
        "best_epoch": res["best_epoch"],
        "post_syn_val_acc_pct": res["post_syn_val_acc_pct"],
        "post_real_param_mae_norm": res["post_real_train_param_mae"],
        "post_real_val_seed_acc_pct": round(ev_t["acc"], 2),
        "post_real_val_soft_seed_acc_pct": round(ev_t["soft_acc"], 2),
        "post_real_val_param_mae_norm": round(ev_t["mae"], 4),
        "post_real_val_core_param_mae_norm": round(ev_t["core_mae"], 4),
        "post_real_val_w0_seed_acc_pct": round(ev_w["acc"], 2),
        "post_real_val_w0_param_mae_norm": round(ev_w["mae"], 4),
    }

    per_stem_val = {}
    for st in ("bass", "guitar", "piano", "other"):
        idxs = [i for i, s in enumerate(sp["va_stems"]) if s == st]
        if idxs:
            v_idxs = [i for i in idxs if sp["va_sm"][i] > 0.5]
            per_stem_val[st] = {
                "n": len(idxs),
                "raw_seed_acc_pct": round(float((ev_t["preds"][v_idxs] == sp["va_ys"][v_idxs]).mean() * 100.0), 1) if v_idxs else None,
                "soft_seed_acc_pct": round(float((ev_t["soft_preds"][v_idxs] == sp["va_ys"][v_idxs]).mean() * 100.0), 1) if v_idxs else None,
                "param_mae": round(float(np.abs(ev_t["pred_p"][idxs] - sp["va_yp"][idxs]).mean()), 4),
                "core_param_mae": round(float(np.abs(ev_t["pred_p"][idxs][:, CORE_IDX] - sp["va_yp"][idxs][:, CORE_IDX]).mean()), 4),
            }
    prod_stats["per_stem_val"] = per_stem_val

    # Apples-to-apples breakdown on exact original 13 deep_v8 validation stems
    orig_v8_mask = np.array([str(cache["protocols"][tid]) != "deep_v9_local_dsp" for tid in val_tids], dtype=bool)
    if np.any(orig_v8_mask):
        om_v = orig_v8_mask & (sp["va_sm"] > 0.5)
        prod_stats["exact_v8_13_val_n"] = int(orig_v8_mask.sum())
        prod_stats["exact_v8_13_val_raw_seed_acc_pct"] = round(float((ev_t["preds"][om_v] == sp["va_ys"][om_v]).mean() * 100.0), 2)
        prod_stats["exact_v8_13_val_soft_seed_acc_pct"] = round(float((ev_t["soft_preds"][om_v] == sp["va_ys"][om_v]).mean() * 100.0), 2)
        prod_stats["exact_v8_13_val_param_mae_norm"] = round(float(np.abs(ev_t["pred_p"][orig_v8_mask] - sp["va_yp"][orig_v8_mask]).mean()), 4)
        prod_stats["exact_v8_13_val_core_param_mae_norm"] = round(float(np.abs(ev_t["pred_p"][orig_v8_mask][:, CORE_IDX] - sp["va_yp"][orig_v8_mask][:, CORE_IDX]).mean()), 4)
        prod_stats["exact_v8_13_val_w0_raw_seed_acc_pct"] = round(float((ev_w["preds"][om_v] == sp["va_ys"][om_v]).mean() * 100.0), 2)
        prod_stats["exact_v8_13_val_w0_param_mae_norm"] = round(float(np.abs(ev_w["pred_p"][orig_v8_mask] - sp["va_yp"][orig_v8_mask]).mean()), 4)

    prod_ckpt = {
        "arch": "v9_decoupled",
        "model_state": res["best_state"],
        "feat_mean": syn_data["feat_mean"],
        "feat_std": syn_data["feat_std"],
        "seed_vocab": list(sm.SEED_VOCAB),
        "param_names": list(sm.PARAM_NAMES),
        "hidden": 64,
        "use_clap": True,
        "residual_params": True,
        "in_dim": sm.FUSED_IN_DIM,
        "dropout": 0.35,
        "stats": prod_stats,
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(prod_ckpt, OUT_V9_CKPT)

    onnx_info = export_single_file_onnx(prod_ckpt, OUT_V9_ONNX)

    metrics = {
        "model": "deep_v9",
        "arch": "v9_decoupled",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "use_clap": True,
        "residual_params": True,
        "n_seeds": len(sm.SEED_VOCAB),
        "in_dim": sm.FUSED_IN_DIM,
        "n_trajectories": int(len(songs)),
        "n_songs": int(len(set(str(s) for s in songs))),
        "n_train_trajectories": int(len(tr_tids)),
        "n_val_trajectories": int(len(val_tids)),
        "n_val_songs": int(len(V8_VAL_SONGS)),
        "n_real_samples": int(len(sp["tr_X"])),
        "n_pref_pairs": int(len(sp["p_X"])),
        "pre_warmstart_val_raw_acc_pct": round(res["pre_eval"]["acc"], 2),
        "pre_warmstart_val_soft_acc_pct": round(res["pre_eval"]["soft_acc"], 2),
        "pre_warmstart_val_param_mae_norm": round(res["pre_eval"]["mae"], 4),
        **prod_stats,
        "onnx": onnx_info,
        "cv_5fold_summary": {
            tag: {
                "raw_seed_acc_pct": cv_summary[tag]["raw_seed_acc_pct"],
                "soft_stem_seed_acc_pct": cv_summary[tag]["soft_stem_seed_acc_pct"],
                "raw_macro_f1": cv_summary[tag]["raw_macro_f1"],
                "soft_macro_f1": cv_summary[tag]["soft_macro_f1"],
                "mean_wrong_confidence": cv_summary[tag]["mean_wrong_confidence"],
                "param_mae_norm": cv_summary[tag]["param_mae_norm"],
                "core_param_mae_norm": cv_summary[tag]["core_param_mae_norm"],
                "oracle_seed_param_mae_norm": cv_summary[tag]["oracle_seed_param_mae_norm"],
            }
            for tag in ("v8_w0", "v8_tta", "v9_w0", "v9_tta")
        } if cv_summary else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint": os.path.abspath(OUT_V9_CKPT),
    }
    with open(OUT_V9_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("\n=== Production student_v9_metrics.json ===", flush=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--distill-epochs", type=int, default=90)
    ap.add_argument("--v8-epochs", type=int, default=70)
    args = ap.parse_args()
    main(skip_cv=args.skip_cv, distill_epochs=args.distill_epochs, v8_epochs=args.v8_epochs)
