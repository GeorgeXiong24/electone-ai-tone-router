"""Hybrid Preference Distillation on RTX 5070 (Phase 1.3)."""
import glob
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import audio_features as af  # noqa: E402
import student_model as sm  # noqa: E402

CKPT_12 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase12.pt")
CKPT_13 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase13.pt")
METRICS_13 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase13_metrics.json")
NPZ_PATH = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets", "synthetic_phase12.npz")
TRAJ_GLOB = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories", "*", "*_trajectory.json")


def _extract_multi_windows(wav_path, sr=22050, n_win=3):
    """Extract up to `n_win` active 4.5s feature vectors from a cleaned stem."""
    import librosa
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    win = int(4.5 * sr)
    if len(y) <= win:
        return [af.extract_features(y, sr=sr)]
    # Pick top n_win non-overlapping highest-RMS windows
    hop = int(2.0 * sr)
    cands = []
    for i in range(0, len(y) - win + 1, hop):
        rms = float(np.sqrt(np.mean(y[i:i + win] ** 2)))
        cands.append((rms, i))
    cands.sort(reverse=True)
    chosen = []
    for _rms, i in cands:
        if all(abs(i - j) >= win // 2 for j in chosen):
            chosen.append(i)
        if len(chosen) >= n_win:
            break
    if not chosen:
        chosen = [0]
    return [af.extract_features(y[i:i + win], sr=sr) for i in chosen]


def load_real_trajectories(feat_mean, feat_std):
    win_X, win_ys, win_yp = [], [], []
    pref_X, pref_w, pref_l = [], [], []
    n_traj = 0

    for tp in sorted(glob.glob(TRAJ_GLOB)):
        try:
            d = json.load(open(tp, encoding="utf-8"))
        except Exception:
            continue
        traj = d.get("trajectory", [])
        if not traj:
            continue
        w_idx = int(d.get("winner_idx", 0))
        win_entry = traj[w_idx]
        cfg = win_entry.get("config", {})
        if cfg.get("engine") != "seed_sfz":
            continue
        seed_name = cfg.get("seed_instrument", "none")
        if seed_name not in sm.SEED_TO_IDX:
            continue
        cleaned_wav = win_entry.get("cleaned_wav")
        if not cleaned_wav or not os.path.isfile(cleaned_wav):
            continue

        n_traj += 1
        kb_oh = sm.KB_TO_OH.get(d.get("keyboard", "right"), sm.KB_TO_OH["right"])
        ys = sm.SEED_TO_IDX[seed_name]
        yp_win = sm.encode_params(cfg["sfz"], seed_name)

        feats = _extract_multi_windows(cleaned_wav, n_win=3)
        for feat in feats:
            xn = (feat - feat_mean) / feat_std
            xin = np.concatenate([xn, kb_oh]).astype(np.float32)
            win_X.append(xin)
            win_ys.append(ys)
            win_yp.append(yp_win)

        # Preference pairs: winner vs any non-winning iteration
        for idx_i, entry in enumerate(traj):
            if idx_i == w_idx:
                continue
            l_cfg = entry.get("config", {})
            if l_cfg.get("seed_instrument") != seed_name:
                continue
            yp_lose = sm.encode_params(l_cfg["sfz"], seed_name)
            if np.linalg.norm(yp_win - yp_lose) < 1e-4:
                continue
            xn = (feats[0] - feat_mean) / feat_std
            xin = np.concatenate([xn, kb_oh]).astype(np.float32)
            pref_X.append(xin)
            pref_w.append(yp_win)
            pref_l.append(yp_lose)

    return {
        "n_traj": n_traj,
        "win_X": np.stack(win_X).astype(np.float32) if win_X else np.zeros((0, 87), dtype=np.float32),
        "win_ys": np.array(win_ys, dtype=np.int64),
        "win_yp": np.stack(win_yp).astype(np.float32) if win_yp else np.zeros((0, 8), dtype=np.float32),
        "pref_X": np.stack(pref_X).astype(np.float32) if pref_X else np.zeros((0, 87), dtype=np.float32),
        "pref_w": np.stack(pref_w).astype(np.float32) if pref_w else np.zeros((0, 8), dtype=np.float32),
        "pref_l": np.stack(pref_l).astype(np.float32) if pref_l else np.zeros((0, 8), dtype=np.float32),
    }


def main(epochs=120, lr=5e-4):
    t0 = time.perf_counter()
    ckpt = torch.load(CKPT_12, map_location="cpu", weights_only=False)
    feat_mean, feat_std = ckpt["feat_mean"], ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]

    # Synthetic replay + val split (matching train_student.py split)
    syn = np.load(NPZ_PATH)
    X_raw, y_seed, y_params, kb_role = syn["X"], syn["y_seed"], syn["y_params"], syn["kb_role"]
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for cls in range(len(seed_vocab)):
        idxs = np.where(y_seed == cls)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(0.15 * len(idxs))))
        val_idx.extend(idxs[:n_val].tolist())
        train_idx.extend(idxs[n_val:].tolist())
    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)

    def build_in(idxs):
        Xn = (X_raw[idxs] - feat_mean) / feat_std
        return np.concatenate([Xn, kb_role[idxs]], axis=1).astype(np.float32)

    X_syn_tr = torch.from_numpy(build_in(train_idx))
    ys_syn_tr = torch.from_numpy(y_seed[train_idx].astype(np.int64))
    yp_syn_tr = torch.from_numpy(y_params[train_idx].astype(np.float32))

    X_syn_va = torch.from_numpy(build_in(val_idx))
    ys_syn_va = torch.from_numpy(y_seed[val_idx].astype(np.int64))
    yp_syn_va = torch.from_numpy(y_params[val_idx].astype(np.float32))

    real = load_real_trajectories(feat_mean, feat_std)
    print(f"Loaded {real['n_traj']} seed_sfz trajectories -> {len(real['win_X'])} real samples, {len(real['pref_X'])} pref pairs", flush=True)
    if len(real["win_X"]) == 0:
        raise RuntimeError("No real seed_sfz trajectories found for distillation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.VoiceConfigStudent(in_dim=87, n_seeds=len(seed_vocab), n_params=len(sm.PARAM_NAMES)).to(device)
    model.load_state_dict(ckpt["model_state"])

    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    X_r = torch.from_numpy(real["win_X"]).to(device)
    ys_r = torch.from_numpy(real["win_ys"]).to(device)
    yp_r = torch.from_numpy(real["win_yp"]).to(device)
    has_pref = len(real["pref_X"]) > 0
    if has_pref:
        Xp = torch.from_numpy(real["pref_X"]).to(device)
        pw = torch.from_numpy(real["pref_w"]).to(device)
        pl = torch.from_numpy(real["pref_l"]).to(device)

    # Measure Phase 1.2 baseline real-song MAE before distillation
    model.eval()
    with torch.no_grad():
        _, pre_p = model(X_r)
        pre_real_mae = float(torch.abs(pre_p - yp_r).mean().item())
        vs_log, _ = model(X_syn_va.to(device))
        pre_syn_acc = float((vs_log.argmax(dim=1) == ys_syn_va.to(device)).float().mean().item()) * 100.0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    syn_loader = DataLoader(TensorDataset(X_syn_tr, ys_syn_tr, yp_syn_tr), batch_size=64, shuffle=True)

    best_real_mae = float("inf")
    best_state = None
    best_stats = {}

    for ep in range(1, epochs + 1):
        model.train()
        for bx, bys, byp in syn_loader:
            bx, bys, byp = bx.to(device), bys.to(device), byp.to(device)
            opt.zero_grad()
            # 1. Synthetic replay loss (prevents catastrophic forgetting)
            s_log, p_pred = model(bx)
            loss_syn = ce_loss(s_log, bys) + 2.0 * reg_loss(p_pred, byp)

            # 2. Real-song winning trajectory loss
            sr_log, pr_pred = model(X_r)
            loss_real = ce_loss(sr_log, ys_r) + 2.5 * reg_loss(pr_pred, yp_r)

            # 3. Preference Margin Ranking loss (closer to winner than loser)
            loss_pref = torch.tensor(0.0, device=device)
            if has_pref:
                _, pp = model(Xp)
                d_win = torch.mean(torch.abs(pp - pw), dim=1)
                d_lose = torch.mean(torch.abs(pp - pl), dim=1)
                loss_pref = torch.mean(torch.relu(d_win - d_lose + 0.05))

            loss = 1.0 * loss_syn + 4.0 * loss_real + 1.5 * loss_pref
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vs_log, vp_pred = model(X_syn_va.to(device))
            syn_acc = float((vs_log.argmax(dim=1) == ys_syn_va.to(device)).float().mean().item()) * 100.0
            _, pr_eval = model(X_r)
            real_mae = float(torch.abs(pr_eval - yp_r).mean().item())

        if syn_acc >= 95.0 and real_mae < best_real_mae:
            best_real_mae = real_mae
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_stats = {
                "best_epoch": ep,
                "post_syn_val_acc_pct": round(syn_acc, 2),
                "post_real_param_mae_norm": round(real_mae, 4),
            }

        if ep % 30 == 0 or ep == epochs:
            print(f"  epoch {ep:3d}/{epochs} | syn_val_acc={syn_acc:.1f}% | real_mae={real_mae:.4f}", flush=True)

    torch.save({
        "model_state": best_state or {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "seed_vocab": seed_vocab,
        "param_names": sm.PARAM_NAMES,
        "stats": best_stats,
    }, CKPT_13)

    metrics = {
        "device": str(device),
        "n_trajectories": real["n_traj"],
        "n_real_samples": int(len(real["win_X"])),
        "n_pref_pairs": int(len(real["pref_X"])),
        "pre_syn_val_acc_pct": round(pre_syn_acc, 2),
        "pre_real_param_mae_norm": round(pre_real_mae, 4),
        **best_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint": os.path.abspath(CKPT_13),
    }
    with open(METRICS_13, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
