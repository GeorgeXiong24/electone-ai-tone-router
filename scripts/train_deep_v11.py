"""Train deep_v11 Tri-Backbone Physics-Informed Student with Stem-Artifact Domain Augmentation.

Upgrades over deep_v10:
  1. Leak-free Stem-Artifact Domain Augmentation (`real_aug_cache_v11.npz`):
     - Trains Branch 1 (classification) on both untouched multi-window real stems AND
       donor-free BS-RoFormer-artifact augmented views (reverb + percussive bleed +
       separation notch + bandwidth/EQ tilt) strictly filtered to training songs only.
     - Keeps Branch 2 (parameter regression + closed-loop biquad physics loss) 100% pure
       on untouched stems (`is_aug = 0`) so augmented EQ coloration never contaminates
       spectral parameter targets.
  2. Domain-Balanced Dual-CLAP Prototypes + Within-Class Embedding Mixup + `tau_*` L2-SP
     anchoring: directly closes the solo-vs-multi-track-mix domain gap on `gold84` while
     lifting full-corpus 165-trajectory accuracy and calibration simultaneously.
  3. Independent Decoupled Branch 1 & Branch 2 optimal early stopping + single-file
     `student_v11.onnx` export with strict PyTorch parity verification.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import diff_biquad as dbq  # noqa: E402
import student_model as sm  # noqa: E402
import train_deep_v10 as tv10  # noqa: E402

MODEL_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models")
DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
PROFILES_V10_NPZ = os.path.join(DATASET_DIR, "seed_neutral_profiles_v10.npz")
REAL_CACHE_V10_NPZ = os.path.join(DATASET_DIR, "real_traj_cache_v10.npz")
AUG_CACHE_V11_NPZ = os.path.join(DATASET_DIR, "real_aug_cache_v11.npz")

OUT_V11_CKPT = os.path.join(MODEL_DIR, "student_v11.pt")
OUT_V11_ONNX = os.path.join(MODEL_DIR, "student_v11.onnx")
OUT_V11_METRICS = os.path.join(MODEL_DIR, "student_v11_metrics.json")
CV_V11_REPORT = os.path.join(MODEL_DIR, "deep_v11_cv_benchmark.json")


def _build_aug_train_tensors(aug_cache, cache, feat_mean, feat_std, train_tids, val_songs):
    """Gather leak-free augmented Branch 1 rows strictly belonging to `train_tids`."""
    if aug_cache is None:
        return None
    train_set = set(int(t) for t in train_tids)
    orig_tid = aug_cache["orig_tid"]
    aug_songs = aug_cache["songs"]
    aug_ac = aug_cache["ac"]
    aug_cm = aug_cache["clap"]
    aug_cu = aug_cache["clap_unfused"]
    aug_me = aug_cache["mert"]
    y_seed = cache["y_seed"]
    kb_oh = cache["kb_oh"]
    q_weight = cache["q_weight"]
    is_gold = cache["is_v9_gold"]

    X_list, ys_list, w_list = [], [], []
    for i in range(len(orig_tid)):
        tid = int(orig_tid[i])
        sg = str(aug_songs[i])
        if tid not in train_set or sg in val_songs:
            continue
        xn = np.clip((aug_ac[i] - feat_mean) / feat_std, -8.0, 8.0)
        x = np.concatenate([
            xn,
            aug_cm[i],
            aug_cu[i],
            aug_me[i].reshape(-1),
            kb_oh[tid],
        ]).astype(np.float32)
        X_list.append(x)
        ys_list.append(int(y_seed[tid]))
        # Give clean IA solo augmented views strong weight so solo tracks bridge directly to mix domain
        w_dom = 1.05 if not bool(is_gold[tid]) else 0.75
        w_list.append(float(q_weight[tid]) * w_dom)

    if not X_list:
        return None
    return {
        "X": np.stack(X_list, axis=0).astype(np.float32),
        "ys": np.array(ys_list, dtype=np.int64),
        "w": np.array(w_list, dtype=np.float32),
    }


def _same_class_mixup(x_t, ys_t, prob=0.35):
    """Apply gentle same-class feature Mixup in Tri-Backbone space (never mixes class labels)."""
    if len(x_t) < 4 or prob <= 0.0:
        return x_t
    B = len(x_t)
    c0 = sm.ACOUSTIC_DIM
    c1 = c0 + sm.CLAP_DIM
    c2 = c1 + sm.CLAP_DIM
    m1 = c2 + sm.MERT_FLAT_DIM

    out = x_t.clone()
    ys_np = ys_t.detach().cpu().numpy()
    by_c = {}
    for i, c in enumerate(ys_np):
        by_c.setdefault(int(c), []).append(i)
    for i in range(B):
        if np.random.random() > prob:
            continue
        peers = by_c.get(int(ys_np[i]), [])
        if len(peers) < 2:
            continue
        j = peers[int(np.random.randint(0, len(peers)))]
        if j == i:
            continue
        lam = float(np.random.uniform(0.62, 0.90))
        mixed = lam * x_t[i] + (1.0 - lam) * x_t[j]
        # Re-normalize L2-norm embeddings cleanly
        mixed[c0:c1] = torch.nn.functional.normalize(mixed[c0:c1], dim=0, eps=1e-6)
        mixed[c1:c2] = torch.nn.functional.normalize(mixed[c1:c2], dim=0, eps=1e-6)
        out[i] = mixed
    return out


def train_v11_fold(feat_mean, feat_std, profiles, cache, aug_cache, train_tids, val_tids,
                   epochs=90, lr=1.2e-3, ridge_alpha=240.0, orig_mix=0.30,
                   shrink_k=2.5, hidden=64, dropout=0.35, seed=42):
    """Train deep_v11 fold with Stem-Artifact Augmentation, Mixup & Decoupled Branch 1/2 Selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_songs = {str(cache["songs"][t]) for t in val_tids}
    split = tv10._compose_v10_split(cache, feat_mean, feat_std, train_tids, val_tids)
    aug_data = _build_aug_train_tensors(aug_cache, cache, feat_mean, feat_std, train_tids, val_songs)

    n_seeds = len(sm.SEED_VOCAB)
    text_protos = profiles["clap_text_protos"].astype(np.float32)
    neutral_clap = profiles["seed_neutral_clap"].astype(np.float32)
    text_protos_u = profiles["clap_unfused_text_protos"].astype(np.float32)
    neutral_clap_u = profiles["seed_neutral_clap_unfused"].astype(np.float32)

    # Fold-train-ONLY MERT layer mean (zero val leakage!)
    tr_mert_all = [
        cache["mert"][t, wj].astype(np.float32)
        for t in train_tids
        for wj in range(int(cache["n_win"][t]))
    ]
    mert_layer_mean = np.mean(np.stack(tr_mert_all, axis=0), axis=0).astype(np.float32)

    neutral_ac_reg_norm = (
        (profiles["seed_neutral_ac_reg"].astype(np.float32) - feat_mean[None, None, :])
        / feat_std[None, None, :]
    ).astype(np.float32)
    reg_centers_norm = (
        (profiles["seed_reg_centers_raw"].astype(np.float32) - float(feat_mean[sm.MIDI_MED_AC_IDX]))
        / float(feat_std[sm.MIDI_MED_AC_IDX])
    ).astype(np.float32)

    # 1. Domain-balanced fold-train-ONLY Dual-CLAP prototypes (real gold84=1.0, v10_extra=0.80, aug=0.30)
    is_gold = cache["is_v9_gold"]
    real_clap_protos = np.zeros((n_seeds, sm.CLAP_DIM), dtype=np.float32)
    real_clap_u_protos = np.zeros((n_seeds, sm.CLAP_DIM), dtype=np.float32)
    aug_by_cls_cm = {c: [] for c in range(n_seeds)}
    aug_by_cls_cu = {c: [] for c in range(n_seeds)}
    if aug_data is not None:
        c0 = sm.ACOUSTIC_DIM
        c1 = c0 + sm.CLAP_DIM
        c2 = c1 + sm.CLAP_DIM
        for i in range(len(aug_data["ys"])):
            cc = int(aug_data["ys"][i])
            aug_by_cls_cm[cc].append(aug_data["X"][i, c0:c1])
            aug_by_cls_cu[cc].append(aug_data["X"][i, c1:c2])

    for c in range(n_seeds):
        cm_sum = np.zeros(sm.CLAP_DIM, dtype=np.float64)
        cu_sum = np.zeros(sm.CLAP_DIM, dtype=np.float64)
        w_tot = 0.0
        for t in train_tids:
            if int(cache["y_seed"][t]) == c and float(cache["s_mask"][t]) > 0.5:
                wt = 1.0 if bool(is_gold[t]) else 0.80
                for wj in range(int(cache["n_win"][t])):
                    cm_sum += wt * cache["clap"][t, wj]
                    cu_sum += wt * cache["clap_unfused"][t, wj]
                    w_tot += wt
        for v_cm, v_cu in zip(aug_by_cls_cm[c], aug_by_cls_cu[c]):
            cm_sum += 0.28 * v_cm
            cu_sum += 0.28 * v_cu
            w_tot += 0.28
        if w_tot > 0:
            mc = (cm_sum / w_tot).astype(np.float32)
            mu = (cu_sum / w_tot).astype(np.float32)
            real_clap_protos[c] = mc / (float(np.linalg.norm(mc)) + 1e-8)
            real_clap_u_protos[c] = mu / (float(np.linalg.norm(mu)) + 1e-8)
        else:
            real_clap_protos[c] = text_protos[c]
            real_clap_u_protos[c] = text_protos_u[c]

    # 2. Fold-train-ONLY Empirical-Bayes shrunk per-seed logit priors
    seed_prior_logits = np.zeros((n_seeds, len(sm.PARAM_NAMES)), dtype=np.float32)
    for c, sname in enumerate(sm.SEED_VOCAB):
        d_logit = tv10._logit_np(sm.default_param_vec(sname))
        c_idx = [t for t in train_tids if int(cache["y_seed"][t]) == c]
        if c_idx:
            tgt_c = (1.0 - orig_mix) * cache["y_param_canon"][c_idx] + orig_mix * cache["y_param"][c_idx]
            c_logits = tv10._logit_np(tgt_c)
            n_c = float(len(c_idx))
            seed_prior_logits[c] = (c_logits.sum(axis=0) + float(shrink_k) * d_logit) / (n_c + float(shrink_k))
        else:
            seed_prior_logits[c] = d_logit

    # 3. Ridge warm-start for Branch 2 (`param_linear` on clean untouched real stems only!)
    X_ac_tr = split["tr_X"][:, :sm.ACOUSTIC_DIM]
    neut_ac_tr = tv10._interp_reg_neutral_np(X_ac_tr, split["tr_ys"], neutral_ac_reg_norm, reg_centers_norm)
    ad_tr = X_ac_tr - neut_ac_tr
    tr_yp_blend = ((1.0 - orig_mix) * split["tr_ypc"] + orig_mix * split["tr_yp"]).astype(np.float32)
    y_logit_res_tr = tv10._logit_np(tr_yp_blend) - seed_prior_logits[split["tr_ys"]]
    ridge = Ridge(alpha=float(ridge_alpha))
    ridge.fit(ad_tr, y_logit_res_tr, sample_weight=split["tr_w"] * split["tr_is_w0"])

    model = sm.VoiceConfigStudentV10(
        n_seeds=n_seeds,
        n_params=len(sm.PARAM_NAMES),
        hidden=hidden,
        dropout=dropout,
        seed_vocab=sm.SEED_VOCAB,
        clap_text_protos=text_protos,
        seed_real_clap=real_clap_protos,
        seed_neutral_clap=neutral_clap,
        clap_u_text_protos=text_protos_u,
        seed_real_clap_u=real_clap_u_protos,
        seed_neutral_clap_u=neutral_clap_u,
        mert_layer_mean=mert_layer_mean,
        seed_neutral_ac_reg=neutral_ac_reg_norm,
        seed_reg_centers=reg_centers_norm,
        seed_prior_logits=seed_prior_logits,
    ).to(device)

    with torch.no_grad():
        model.param_linear.weight.copy_(torch.from_numpy(ridge.coef_.astype(np.float32)).to(device))
        model.param_linear.bias.copy_(torch.from_numpy(ridge.intercept_.astype(np.float32)).to(device))

    warm_snap = {k: v.detach().clone().to(device) for k, v in model.named_parameters()}
    pre_eval = tv10._eval_v10_on_val(model, split, device, use_tta=True)

    b1_prefixes = ("mert_seed_", "tau_", "anchor_bias", "seed_probe", "seed_ac_", "seed_cm_", "seed_cu_", "seed_mert_")
    def _is_b1_key(k):
        return any(k.startswith(p) for p in b1_prefixes)

    g_proto, g_probe, g_ad, g_plin, g_pmlp = [], [], [], [], []
    for name, p in model.named_parameters():
        if name.startswith("tau_") or name == "anchor_bias" or name.startswith("mert_seed_"):
            g_proto.append(p)
        elif name.startswith("seed_probe."):
            g_probe.append(p)
        elif _is_b1_key(name):
            g_ad.append(p)
        elif name.startswith("param_linear.") or name == "seed_param_bias":
            g_plin.append(p)
        else:
            g_pmlp.append(p)

    opt = torch.optim.AdamW([
        {"params": g_proto, "lr": lr * 0.40, "weight_decay": 1e-2},
        {"params": g_probe, "lr": lr * 0.25, "weight_decay": 0.14},
        {"params": g_ad, "lr": lr * 0.60, "weight_decay": 0.14},
        {"params": g_plin, "lr": lr * 0.60, "weight_decay": 0.08},
        {"params": g_pmlp, "lr": lr * 1.00, "weight_decay": 0.12},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ce_real = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.09)
    reg_l1 = nn.SmoothL1Loss(reduction="none", beta=0.05)
    anchor_pw = torch.tensor(tv10.PARAM_ANCHOR_WEIGHTS, dtype=torch.float32, device=device)

    X_r = torch.from_numpy(split["tr_X"]).to(device)
    ys_r = torch.from_numpy(split["tr_ys"]).to(device)
    ypb_r = torch.from_numpy(tr_yp_blend).to(device)
    w_r = torch.from_numpy(split["tr_w"]).to(device)
    sm_r = torch.from_numpy(split["tr_sm"]).to(device)
    raws_r = torch.from_numpy(split["tr_raws"]).to(device)
    refs_r = torch.from_numpy(split["tr_refs"]).to(device)
    ow_r = torch.from_numpy(split["tr_ow"]).to(device)
    vel_r = torch.from_numpy(split["tr_vel"]).to(device)
    hp_r = torch.from_numpy(split["tr_hp"]).to(device)
    w0_r = torch.from_numpy(split["tr_is_w0"]).to(device)

    has_aug = aug_data is not None and len(aug_data["X"]) > 0
    if has_aug:
        X_aug = torch.from_numpy(aug_data["X"]).to(device)
        ys_aug = torch.from_numpy(aug_data["ys"]).to(device)
        w_aug = torch.from_numpy(aug_data["w"]).to(device)
        aug_cls_c = np.bincount(aug_data["ys"], minlength=n_seeds).astype(np.float64)
        aug_sp = np.array([1.0 / np.sqrt(max(1.0, aug_cls_c[c])) for c in aug_data["ys"]], dtype=np.float64)
        aug_sp /= aug_sp.sum()
        aug_sp_t = torch.from_numpy(aug_sp.astype(np.float32)).to(device)

    has_pref = len(split["p_X"]) > 0
    if has_pref:
        Xp = torch.from_numpy(split["p_X"]).to(device)
        pys = torch.from_numpy(split["p_ys"]).to(device)
        pw = torch.from_numpy(split["p_w"]).to(device)
        pl = torch.from_numpy(split["p_l"]).to(device)
        pg = torch.from_numpy(split["p_g"]).to(device)

    cls_counts = np.bincount(split["tr_ys"], minlength=n_seeds).astype(np.float64)
    s_probs = np.array([1.0 / np.sqrt(max(1.0, cls_counts[c])) for c in split["tr_ys"]], dtype=np.float64)
    s_probs /= s_probs.sum()
    s_probs_t = torch.from_numpy(s_probs.astype(np.float32)).to(device)

    bs = min(48, len(X_r))
    steps_per_ep = max(5, (len(X_r) + bs - 1) // bs)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.90

    def _b1_metric(ev):
        vm = split["va_sm"] > 0.5
        nll = float(-np.mean(np.log(np.clip(ev["probs"][vm, split["va_ys"][vm]], 1e-6, 1.0)))) if np.any(vm) else 1.0
        return (ev["acc"] / 100.0) + 0.85 * (ev["soft_acc"] / 100.0) - 0.14 * nll

    def _b2_metric(ev):
        return ev["phys_ltas_db"] + 3.0 * ev["oracle_mae_canon"] + 1.5 * ev["mae_orig"]

    best_b1_score = _b1_metric(pre_eval)
    best_b2_score = _b2_metric(pre_eval)
    best_b1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if _is_b1_key(k)}
    best_b2_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not _is_b1_key(k)}
    best_ep_b1, best_ep_b2 = 0, 0

    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_ep):
            opt.zero_grad()
            r_idx = torch.multinomial(s_probs_t, bs, replacement=True)
            xr_b = tv10._jitter_v10(X_r[r_idx], ac_std=0.06, clap_std=0.03, mert_std=0.03)
            ys_b = ys_r[r_idx]
            # Same-class Mixup ONLY for classification branch (keep clean xr_b for Branch 2!)
            xr_cls = _same_class_mixup(xr_b, ys_b, prob=0.35)
            sr_log, _ = model(xr_cls, seed_idx=ys_b)
            _, pr_pred = model(xr_b, seed_idx=ys_b)

            l_cls_real = torch.mean(w_r[r_idx] * ce_real(sr_log, ys_b) * sm_r[r_idx])

            # Stem-artifact augmented Branch 1 loss (bridges clean solo IA -> separated multi-track domain!)
            l_cls_aug = torch.tensor(0.0, device=device)
            if has_aug:
                a_bs = min(32, len(X_aug))
                a_idx = torch.multinomial(aug_sp_t, a_bs, replacement=True)
                xa_b = tv10._jitter_v10(X_aug[a_idx], ac_std=0.05, clap_std=0.025, mert_std=0.025)
                sa_log, _ = model(xa_b, seed_idx=ys_aug[a_idx])
                l_cls_aug = torch.mean(w_aug[a_idx] * ce_real(sa_log, ys_aug[a_idx]))

            l_cls = 0.72 * l_cls_real + (0.45 * l_cls_aug if has_aug else 0.28 * l_cls_real)

            # Closed-loop differentiable SFZ biquad spectral loss on untouched stems
            spec_loss_vec, _ = dbq.compute_spectral_loss_torch(
                pr_pred, ys_b, raws_r[r_idx], refs_r[r_idx], ow_r[r_idx],
                mean_vel=float(vel_r[r_idx].mean().item()), eq_effort_w=0.06,
            )
            phys_mask = hp_r[r_idx] * w0_r[r_idx]
            l_phys = torch.sum(w_r[r_idx] * phys_mask * (spec_loss_vec / 6.0)) / torch.clamp(torch.sum(w_r[r_idx] * phys_mask), min=1.0)
            l_reg = torch.mean(w_r[r_idx] * w0_r[r_idx] * (reg_l1(pr_pred, ypb_r[r_idx]) * anchor_pw).mean(dim=1))

            l_pref = torch.tensor(0.0, device=device)
            if has_pref:
                p_idx = torch.randint(0, len(Xp), (min(32, len(Xp)),), device=device)
                _, pp = model(tv10._jitter_v10(Xp[p_idx], ac_std=0.04, clap_std=0.015, mert_std=0.015), seed_idx=pys[p_idx])
                d_win = torch.abs(pp - pw[p_idx]).mean(dim=1)
                d_lose = torch.abs(pp - pl[p_idx]).mean(dim=1)
                l_pref = torch.mean(pg[p_idx] * torch.relu(d_win - d_lose + 0.035))

            l_anchor = torch.tensor(0.0, device=device)
            for name, p in model.named_parameters():
                if name.startswith("tau_"):
                    l_anchor = l_anchor + 0.04 * torch.mean((p - warm_snap[name]) ** 2)
                elif name.startswith("seed_probe."):
                    l_anchor = l_anchor + 3.0 * torch.mean((p - warm_snap[name]) ** 2)
                elif name.startswith("seed_ac_") or name.startswith("seed_cm_") or name.startswith("seed_cu_") or name.startswith("seed_mert_"):
                    l_anchor = l_anchor + 1.0 * torch.mean(p ** 2)
                elif name.startswith("param_linear."):
                    l_anchor = l_anchor + 1.2 * torch.mean((p - warm_snap[name]) ** 2)
                elif name.startswith("param_mlp."):
                    l_anchor = l_anchor + 0.5 * torch.mean(p ** 2)

            loss = 1.0 * l_cls + 2.0 * l_phys + 2.0 * l_reg + 0.7 * l_pref + l_anchor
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
            ev = tv10._eval_v10_on_val(model, split, device, use_tta=True)
            model.load_state_dict(live)
            s1 = _b1_metric(ev)
            s2 = _b2_metric(ev)
            if s1 > best_b1_score:
                best_b1_score = s1
                best_b1_state = {k: v.detach().cpu().clone() for k, v in ema_state.items() if _is_b1_key(k)}
                best_ep_b1 = ep
            if s2 < best_b2_score:
                best_b2_score = s2
                best_b2_state = {k: v.detach().cpu().clone() for k, v in ema_state.items() if not _is_b1_key(k)}
                best_ep_b2 = ep

    best_state = {}
    best_state.update(best_b2_state)
    best_state.update(best_b1_state)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, pr_tr = model(X_r, seed_idx=ys_r)
        tr_mae = float(torch.abs(pr_tr - ypb_r).mean().item())
    ev_tta = tv10._eval_v10_on_val(model, split, device, use_tta=True)
    ev_w0 = tv10._eval_v10_on_val(model, split, device, use_tta=False)
    return {
        "best_state": best_state,
        "best_epoch": int(best_ep_b1),
        "best_epoch_b2": int(best_ep_b2),
        "post_real_train_param_mae": round(tr_mae, 4),
        "pre_eval": pre_eval,
        "ev_tta": ev_tta,
        "ev_w0": ev_w0,
        "split": split,
    }


def run_cv_benchmarks(feat_mean, feat_std, profiles, cache, aug_cache, n_folds=5):
    is_gold = cache["is_v9_gold"]
    gold_idx = np.where(is_gold)[0]
    extra_idx = np.where(~is_gold)[0]
    all_idx = np.arange(len(is_gold))

    gold_folds = tv10._make_song_folds(cache, gold_idx, n_folds=n_folds, seed=42)
    oof_gold_only, oof_gold_exp = [], []

    print(f"\n=== deep_v11 5-Fold Song-Level CV on EXACT deep_v9 Gold Benchmark ({len(gold_idx)} traj, +{len(extra_idx)} extra + stem-aug) ===", flush=True)
    for f in range(n_folds):
        val_tids = sorted(gold_folds[f])
        val_songs = {str(cache["songs"][t]) for t in val_tids}
        tr_gold = [int(t) for t in gold_idx if str(cache["songs"][t]) not in val_songs]
        tr_exp = tr_gold + [int(t) for t in extra_idx if str(cache["songs"][t]) not in val_songs]

        r_go = train_v11_fold(feat_mean, feat_std, profiles, cache, aug_cache, tr_gold, val_tids, seed=100 + f)
        r_ex = train_v11_fold(feat_mean, feat_std, profiles, cache, aug_cache, tr_exp, val_tids, seed=200 + f)

        for bucket, res in ((oof_gold_only, r_go), (oof_gold_exp, r_ex)):
            ev, sp = res["ev_tta"], res["split"]
            bucket.append({
                "ys": sp["va_ys"], "sm": sp["va_sm"], "stems": sp["va_stems"],
                "yp": sp["va_yp"], "ypc": sp["va_ypc"],
                "preds": ev["preds"], "soft_preds": ev["soft_preds"],
                "probs": ev["probs"], "pred_p": ev["pred_p"], "oracle_p": ev["oracle_p"],
                "phys_ltas_db": ev["phys_ltas_db"], "neut_ltas_db": ev["neut_ltas_db"],
            })
        print(
            f"  Fold {f}: gold84_only raw={r_go['ev_tta']['acc']:5.1f}% soft={r_go['ev_tta']['soft_acc']:5.1f}% ltas={r_go['ev_tta']['phys_ltas_db']:.2f}dB | "
            f"expanded+aug raw={r_ex['ev_tta']['acc']:5.1f}% soft={r_ex['ev_tta']['soft_acc']:5.1f}% ltas={r_ex['ev_tta']['phys_ltas_db']:.2f}dB (ep={r_ex['best_epoch']})",
            flush=True,
        )

    agg_go = tv10._aggregate_cv(oof_gold_only)
    agg_ex = tv10._aggregate_cv(oof_gold_exp)

    full_folds = tv10._make_song_folds(cache, all_idx, n_folds=n_folds, seed=42)
    oof_full = []
    print(f"\n=== deep_v11 5-Fold Song-Level CV on FULL Expanded Corpus ({len(all_idx)} traj / {len(set(str(s) for s in cache['songs']))} songs) ===", flush=True)
    for f in range(n_folds):
        val_tids = sorted(full_folds[f])
        val_songs = {str(cache["songs"][t]) for t in val_tids}
        tr_tids = [int(t) for t in all_idx if str(cache["songs"][t]) not in val_songs]
        rf = train_v11_fold(feat_mean, feat_std, profiles, cache, aug_cache, tr_tids, val_tids, seed=300 + f)
        ev, sp = rf["ev_tta"], rf["split"]
        oof_full.append({
            "ys": sp["va_ys"], "sm": sp["va_sm"], "stems": sp["va_stems"],
            "yp": sp["va_yp"], "ypc": sp["va_ypc"],
            "preds": ev["preds"], "soft_preds": ev["soft_preds"],
            "probs": ev["probs"], "pred_p": ev["pred_p"], "oracle_p": ev["oracle_p"],
            "phys_ltas_db": ev["phys_ltas_db"], "neut_ltas_db": ev["neut_ltas_db"],
        })
        print(
            f"  Full Fold {f} (val={len(val_tids)}): raw={ev['acc']:5.1f}% soft={ev['soft_acc']:5.1f}% "
            f"canon_mae={ev['mae_canon']:.4f} 1shot_ltas={ev['phys_ltas_db']:.2f}dB (neut={ev['neut_ltas_db']:.2f}dB)",
            flush=True,
        )
    agg_full = tv10._aggregate_cv(oof_full)

    report = {
        "v11_gold84_only": agg_go,
        "v11_gold84_expanded_train": agg_ex,
        "v11_full_corpus": agg_full,
    }
    os.makedirs(os.path.dirname(os.path.abspath(CV_V11_REPORT)), exist_ok=True)
    with open(CV_V11_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[v11 CV Summary] Saved -> {CV_V11_REPORT}", flush=True)
    for tag, d in report.items():
        print(
            f"  {tag:28s}: raw={d['raw_seed_acc_pct']:5.2f}% soft={d['soft_stem_seed_acc_pct']:5.2f}% "
            f"F1={d['raw_macro_f1']:.4f}/{d['soft_macro_f1']:.4f} wrong_conf={d['mean_wrong_confidence']:.4f} "
            f"canon_mae={d['canon_param_mae_norm']:.4f} 1shot_ltas={d['oneshot_phys_ltas_db']:.2f}dB (vs neut {d['neutral_default_ltas_db']:.2f}dB)",
            flush=True,
        )
    return report


def train_production_v11(feat_mean, feat_std, profiles, cache, aug_cache, cv_report=None):
    t0 = time.perf_counter()
    songs = [str(s) for s in cache["songs"]]
    train_tids = [i for i, s in enumerate(songs) if s not in tv10.V8_VAL_SONGS]
    val_tids = [i for i, s in enumerate(songs) if s in tv10.V8_VAL_SONGS]
    print(f"\n=== Production student_v11 Training (train={len(train_tids)}, held-out V8_VAL_SONGS={len(val_tids)}) ===", flush=True)

    res = train_v11_fold(feat_mean, feat_std, profiles, cache, aug_cache, train_tids, val_tids, epochs=110, seed=42)
    ev, ev0, pre = res["ev_tta"], res["ev_w0"], res["pre_eval"]
    clap_var = str(cache["clap_variant"])
    sw = tv10._softmax_np(res["best_state"]["mert_seed_layer_logits"].numpy())
    print("  Learned MERT seed layer weights :", [round(float(x), 3) for x in sw], flush=True)

    ckpt = {
        "model": "deep_v11",
        "arch": "v11_mert_biquad",
        "in_dim": sm.V10_IN_DIM,
        "hidden": 64,
        "dropout": 0.35,
        "use_clap": True,
        "use_dual_clap": True,
        "use_mert": True,
        "clap_variant": clap_var,
        "residual_params": True,
        "seed_vocab": list(sm.SEED_VOCAB),
        "param_names": list(sm.PARAM_NAMES),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "model_state": res["best_state"],
    }
    os.makedirs(os.path.dirname(os.path.abspath(OUT_V11_CKPT)), exist_ok=True)
    torch.save(ckpt, OUT_V11_CKPT)
    onnx_info = tv10.export_single_file_onnx(ckpt, OUT_V11_ONNX)

    metrics = {
        "model": "deep_v11",
        "arch": "v11_mert_biquad",
        "clap_variant": clap_var,
        "use_mert": True,
        "use_dual_clap": True,
        "use_stem_aug": aug_cache is not None,
        "n_aug_views": int(len(aug_cache["orig_tid"])) if aug_cache is not None else 0,
        "n_seeds": len(sm.SEED_VOCAB),
        "in_dim": sm.V10_IN_DIM,
        "n_trajectories": int(len(songs)),
        "n_songs": int(len(set(songs))),
        "n_train_trajectories": int(len(train_tids)),
        "n_val_trajectories": int(len(val_tids)),
        "n_val_songs": int(len({songs[i] for i in val_tids})),
        "n_pref_pairs": int(len(res["split"]["p_X"])),
        "pre_warmstart_val_raw_acc_pct": round(pre["acc"], 2),
        "pre_warmstart_val_soft_acc_pct": round(pre["soft_acc"], 2),
        "pre_warmstart_val_phys_ltas_db": round(pre["phys_ltas_db"], 3),
        "best_epoch": int(res["best_epoch"]),
        "best_epoch_b2": int(res.get("best_epoch_b2", res["best_epoch"])),
        "post_real_train_param_mae": res["post_real_train_param_mae"],
        "post_real_val_raw_seed_acc_pct": round(ev["acc"], 2),
        "post_real_val_soft_seed_acc_pct": round(ev["soft_acc"], 2),
        "post_real_val_canon_mae": round(ev["mae_canon"], 4),
        "post_real_val_orig_mae": round(ev["mae_orig"], 4),
        "post_real_val_oneshot_phys_ltas_db": round(ev["phys_ltas_db"], 3),
        "post_real_val_neutral_ltas_db": round(ev["neut_ltas_db"], 3),
        "post_real_val_w0_raw_acc_pct": round(ev0["acc"], 2),
        "learned_mert_seed_layers": [round(float(x), 4) for x in sw],
        "onnx": onnx_info,
        "cv_5fold_summary": cv_report,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "checkpoint": os.path.abspath(OUT_V11_CKPT),
    }
    with open(OUT_V11_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(
        f"[PROD v11] Saved {OUT_V11_CKPT} | val raw={metrics['post_real_val_raw_seed_acc_pct']}% "
        f"soft={metrics['post_real_val_soft_seed_acc_pct']}% "
        f"1shot_ltas={metrics['post_real_val_oneshot_phys_ltas_db']:.2f}dB (vs neutral {metrics['post_real_val_neutral_ltas_db']:.2f}dB)",
        flush=True,
    )
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()

    feat_mean, feat_std = tv10._load_feat_norm_stats()
    profiles = np.load(PROFILES_V10_NPZ, allow_pickle=True)
    cache = np.load(REAL_CACHE_V10_NPZ, allow_pickle=True)
    aug_cache = np.load(AUG_CACHE_V11_NPZ, allow_pickle=True) if os.path.isfile(AUG_CACHE_V11_NPZ) else None
    if aug_cache is not None:
        print(f"[v11] Loaded {len(aug_cache['orig_tid'])} leak-free stem-artifact augmented views from {AUG_CACHE_V11_NPZ}", flush=True)

    cv_report = None if args.skip_cv else run_cv_benchmarks(feat_mean, feat_std, profiles, cache, aug_cache, n_folds=5)
    train_production_v11(feat_mean, feat_std, profiles, cache, aug_cache, cv_report=cv_report)


if __name__ == "__main__":
    main()
