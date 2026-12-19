"""Train VoiceConfigStudent on synthetic ground-truth pairs (Phase 1.2 / deep_v7, RTX 5070)."""
import argparse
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
import student_model as sm  # noqa: E402

NPZ_PATH = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets", "synthetic_phase12.npz")
MODEL_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models")
CKPT_PATH = os.path.join(MODEL_DIR, "student_phase12.pt")
METRICS_PATH = os.path.join(MODEL_DIR, "student_phase12_metrics.json")


def main(epochs=180, batch_size=64, lr=1.5e-3, npz_path=NPZ_PATH,
         out_ckpt=CKPT_PATH, metrics_out=METRICS_PATH, weight_decay=1e-2,
         residual_params=False):
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    data = np.load(npz_path)
    X_raw = data["X"].astype(np.float32)
    y_seed = data["y_seed"].astype(np.int64)
    y_params = data["y_params"].astype(np.float32)
    kb_role = data["kb_role"].astype(np.float32)
    use_clap = "X_clap" in data.files
    X_clap = data["X_clap"].astype(np.float32) if use_clap else None

    # Stratified 85/15 train/val split
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for cls in range(len(sm.SEED_VOCAB)):
        idxs = np.where(y_seed == cls)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(0.15 * len(idxs))))
        val_idx.extend(idxs[:n_val].tolist())
        train_idx.extend(idxs[n_val:].tolist())
    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)

    # Standardize 84-dim audio features on train split only; append [optional 512-dim CLAP] + 3-dim kb_role
    feat_mean = X_raw[train_idx].mean(axis=0)
    feat_std = X_raw[train_idx].std(axis=0) + 1e-6

    def build_in(idxs):
        Xn = (X_raw[idxs] - feat_mean) / feat_std
        if use_clap:
            return np.concatenate([Xn, X_clap[idxs], kb_role[idxs]], axis=1).astype(np.float32)
        return np.concatenate([Xn, kb_role[idxs]], axis=1).astype(np.float32)

    X_tr = torch.from_numpy(build_in(train_idx))
    ys_tr = torch.from_numpy(y_seed[train_idx])
    yp_tr = torch.from_numpy(y_params[train_idx])

    X_va = torch.from_numpy(build_in(val_idx))
    ys_va = torch.from_numpy(y_seed[val_idx])
    yp_va = torch.from_numpy(y_params[val_idx])

    in_dim = sm.FUSED_IN_DIM if use_clap else sm.LEGACY_IN_DIM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training VoiceConfigStudent on {device} | use_clap={use_clap} residual_params={residual_params} in_dim={in_dim} n_seeds={len(sm.SEED_VOCAB)} train={len(X_tr)} val={len(X_va)}", flush=True)

    torch.manual_seed(42)
    model = sm.VoiceConfigStudent(
        in_dim=in_dim, n_seeds=len(sm.SEED_VOCAB), n_params=len(sm.PARAM_NAMES),
        use_clap=use_clap, dropout=0.25 if use_clap else 0.15,
        residual_params=residual_params, seed_vocab=sm.SEED_VOCAB,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05 if use_clap else 0.0)
    reg_loss = nn.SmoothL1Loss()

    tr_loader = DataLoader(TensorDataset(X_tr, ys_tr, yp_tr), batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    best_stats = {}

    X_va_d, ys_va_d, yp_va_d = X_va.to(device), ys_va.to(device), yp_va.to(device)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_acc = 0.0
        for bx, bys, byp in tr_loader:
            bx, bys, byp = bx.to(device), bys.to(device), byp.to(device)
            if use_clap:
                noise = torch.zeros_like(bx)
                noise[:, :sm.ACOUSTIC_DIM] = torch.randn_like(bx[:, :sm.ACOUSTIC_DIM]) * 0.05
                noise[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM] = torch.randn_like(
                    bx[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM]
                ) * 0.02
                bx = bx + noise
            opt.zero_grad()
            s_log, p_pred = model(bx, seed_idx=bys if residual_params else None)
            loss = ce_loss(s_log, bys) + 2.0 * reg_loss(p_pred, byp)
            loss.backward()
            opt.step()
            tr_loss_acc += float(loss.item()) * len(bx)
        sched.step()
        tr_loss = tr_loss_acc / len(X_tr)

        model.eval()
        with torch.no_grad():
            vs_log, vp_pred = model(X_va_d)
            val_loss = float((ce_loss(vs_log, ys_va_d) + 2.0 * reg_loss(vp_pred, yp_va_d)).item())
            acc = float((vs_log.argmax(dim=1) == ys_va_d).float().mean().item()) * 100.0
            param_mae_norm = float(torch.abs(vp_pred - yp_va_d).mean().item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_stats = {
                "best_epoch": ep,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_seed_acc_pct": round(acc, 2),
                "val_param_mae_norm": round(param_mae_norm, 4),
            }
            vp_np = vp_pred.cpu().numpy()
            yt_np = yp_va_d.cpu().numpy()
            ys_np = ys_va_d.cpu().numpy()
            per_param = {}
            for j, pname in enumerate(sm.PARAM_NAMES):
                errs = []
                for idx_i in range(len(vp_np)):
                    sname = sm.SEED_VOCAB[int(ys_np[idx_i])]
                    p_dec = sm.decode_params(vp_np[idx_i], sname)["sfz"][pname]
                    t_dec = sm.decode_params(yt_np[idx_i], sname)["sfz"][pname]
                    errs.append(abs(p_dec - t_dec))
                per_param[pname] = round(float(np.mean(errs)), 4)
            best_stats["val_param_mae_physical"] = per_param

        if ep % 30 == 0 or ep == epochs:
            print(f"  epoch {ep:3d}/{epochs} | tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} val_acc={acc:.1f}%", flush=True)

    torch.save({
        "model_state": best_state,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "seed_vocab": sm.SEED_VOCAB,
        "param_names": sm.PARAM_NAMES,
        "hidden": 384,
        "use_clap": use_clap,
        "residual_params": residual_params,
        "in_dim": in_dim,
        "dropout": 0.25 if use_clap else 0.15,
        "stats": best_stats,
    }, out_ckpt)

    metrics = {
        "device": str(device),
        "use_clap": use_clap,
        "residual_params": residual_params,
        "n_seeds": len(sm.SEED_VOCAB),
        "in_dim": in_dim,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "epochs": epochs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint": os.path.abspath(out_ckpt),
        **best_stats,
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=NPZ_PATH)
    ap.add_argument("--out-ckpt", default=CKPT_PATH)
    ap.add_argument("--metrics-out", default=METRICS_PATH)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--residual-params", action="store_true")
    args = ap.parse_args()
    main(epochs=args.epochs, lr=args.lr, npz_path=args.npz, out_ckpt=args.out_ckpt,
         metrics_out=args.metrics_out, residual_params=args.residual_params)
