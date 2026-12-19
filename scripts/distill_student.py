"""Hybrid Preference Distillation on RTX 5070 (Phase 1.3 / deep_v7 Gemini Audio Teacher)."""
import argparse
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
import clap_scorer  # noqa: E402
import student_model as sm  # noqa: E402

CKPT_12 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase12.pt")
CKPT_13 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase13.pt")
METRICS_13 = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "models", "student_phase13_metrics.json")
NPZ_PATH = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets", "synthetic_phase12.npz")
DEFAULT_TRAJ_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "trajectories_v5")
DEFAULT_MANIFEST = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "verified_stem_seeds.json")


def _extract_multi_windows(wav_path, sr=22050, n_win=3, use_clap=False):
    """Extract up to `n_win` active 4.5s (acoustic_84, optional clap_512) tuples from a cleaned stem."""
    import librosa
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    win = int(4.5 * sr)
    if len(y) <= win:
        segs = [y]
    else:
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
        segs = [y[i:i + win] for i in chosen]

    out = []
    for seg in segs:
        ac = af.extract_features(seg, sr=sr)
        if use_clap:
            ce = clap_scorer.audio_embedding(seg.astype(np.float32), sr=sr)
            if ce is None:
                ce = np.zeros(sm.CLAP_DIM, dtype=np.float32)
            out.append((ac, ce))
        else:
            out.append((ac, None))
    return out


def _compose_in(ac, ce, kb_oh, feat_mean, feat_std, use_clap):
    xn = (ac - feat_mean) / feat_std
    if use_clap:
        return np.concatenate([xn, ce, kb_oh]).astype(np.float32)
    return np.concatenate([xn, kb_oh]).astype(np.float32)


def load_real_trajectories(feat_mean, feat_std, traj_dirs, use_clap=False, manifest_path=DEFAULT_MANIFEST):
    manifest = json.load(open(manifest_path, encoding="utf-8")) if (manifest_path and os.path.isfile(manifest_path)) else {}
    primary_docs = {}
    all_docs = []
    skipped_low_q = 0
    for d_idx, tdir in enumerate(traj_dirs):
        tglob = os.path.join(tdir, "*", "*_trajectory.json")
        for tp in sorted(glob.glob(tglob)):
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

            m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
            if m_entry.get("status") == "bleed_exclude":
                skipped_low_q += 1
                continue
            is_verified = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)
            is_gemini_v7 = d.get("protocol") in ("deep_v7_gemini_audio", "deep_v8_gemini_audio")
            best_ms = float(d.get("best_match_score", 0.0))
            best_ls = float(d.get("best_local_score", 0.0))
            best_clap = float(win_entry.get("local_metrics", {}).get("clap_sim") or 0.0)

            # Quality gate: Gemini audio-audited trajectories pass if match >= 5.5 or (verified & match >= 4.0)
            if is_gemini_v7:
                passes_q = (best_ms >= 5.5) or (is_verified and best_ms >= 4.0)
            else:
                passes_q = (best_ms >= 5.5 and best_ls >= 55.0) or (is_verified and best_clap >= 0.65)
            if not passes_q:
                skipped_low_q += 1
                continue

            all_docs.append(d)
            key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
            # Prefer Gemini native audio teacher (deep_v7) > converged > match_score > local_score
            rank = (
                1 if is_gemini_v7 else 0,
                1 if d.get("converged") else 0,
                best_ms,
                best_ls,
                d_idx,
            )
            if key not in primary_docs or rank > primary_docs[key][0]:
                primary_docs[key] = (rank, d)

    keys = sorted(primary_docs.keys())
    # Song-level 85/15 train/val split (zero same-song leakage across stems)
    songs = sorted({k[0] for k in keys})
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(songs))
    n_val_songs = max(1, int(round(0.15 * len(songs)))) if len(songs) >= 6 else 0
    val_songs = {songs[i] for i in perm[:n_val_songs]}
    val_keys = {k for k in keys if k[0] in val_songs}

    feat_cache = {}

    def get_feats(wav_path):
        if wav_path not in feat_cache:
            feat_cache[wav_path] = _extract_multi_windows(wav_path, n_win=3, use_clap=use_clap)
        return feat_cache[wav_path]

    tr_X, tr_ys, tr_yp, tr_w, tr_smask = [], [], [], [], []
    va_X, va_ys, va_yp, va_smask, va_stems = [], [], [], [], []
    n_gemini = 0
    for key in keys:
        d = primary_docs[key][1]
        is_gemini_v7 = d.get("protocol") in ("deep_v7_gemini_audio", "deep_v8_gemini_audio")
        if is_gemini_v7:
            n_gemini += 1
        traj = d["trajectory"]
        w_idx = int(d.get("winner_idx", 0))
        win_entry = traj[w_idx]
        cfg = win_entry["config"]
        seed_name = cfg["seed_instrument"]
        kb_oh = sm.KB_TO_OH.get(d.get("keyboard", "right"), sm.KB_TO_OH["right"])
        ys = sm.SEED_TO_IDX[seed_name]
        yp_win = sm.encode_params(cfg["sfz"], seed_name)
        best_ms = float(d.get("best_match_score", 0.0))
        q_weight = 1.8 if d.get("converged") else float(np.clip(0.5 + 0.35 * (best_ms - 5.5), 0.5, 1.5))
        if is_gemini_v7:
            q_weight = min(2.2, q_weight * 1.2)

        m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
        is_verified_seed = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)
        s_mask = 1.0 if is_verified_seed else 0.0

        feats = get_feats(win_entry["cleaned_wav"])
        if key in val_keys:
            ac0, ce0 = feats[0]
            va_X.append(_compose_in(ac0, ce0, kb_oh, feat_mean, feat_std, use_clap))
            va_ys.append(ys)
            va_yp.append(yp_win)
            va_smask.append(s_mask)
            va_stems.append(d.get("stem", "other"))
        else:
            for ac, ce in feats:
                tr_X.append(_compose_in(ac, ce, kb_oh, feat_mean, feat_std, use_clap))
                tr_ys.append(ys)
                tr_yp.append(yp_win)
                tr_w.append(q_weight)
                tr_smask.append(s_mask)

    # Harvest parameter & verified cross-seed preference pairs (excluding val_keys)
    pref_X, pref_w, pref_l = [], [], []
    spref_X, spref_w, spref_l = [], [], []
    for d in all_docs:
        key = (d.get("song", ""), d.get("keyboard", ""), d.get("stem", ""))
        if key in val_keys:
            continue
        traj = d["trajectory"]
        w_idx = int(d.get("winner_idx", 0))
        win_entry = traj[w_idx]
        cfg = win_entry["config"]
        seed_name = cfg["seed_instrument"]
        kb_oh = sm.KB_TO_OH.get(d.get("keyboard", "right"), sm.KB_TO_OH["right"])
        ys_win = sm.SEED_TO_IDX[seed_name]
        yp_win = sm.encode_params(cfg["sfz"], seed_name)
        m_entry = manifest.get(f"{d.get('song', '')}|{d.get('stem', '')}", {})
        is_verified_seed = (m_entry.get("status") == "verified" and m_entry.get("seed") == seed_name)

        ac0, ce0 = get_feats(win_entry["cleaned_wav"])[0]
        xin = _compose_in(ac0, ce0, kb_oh, feat_mean, feat_std, use_clap)

        for idx_i, entry in enumerate(traj):
            if idx_i == w_idx:
                continue
            l_cfg = entry.get("config", {})
            l_seed = l_cfg.get("seed_instrument", "none")
            if l_seed not in sm.SEED_TO_IDX:
                continue
            if l_seed == seed_name:
                yp_lose = sm.encode_params(l_cfg["sfz"], seed_name)
                if np.linalg.norm(yp_win - yp_lose) < 1e-4:
                    continue
                pref_X.append(xin)
                pref_w.append(yp_win)
                pref_l.append(yp_lose)
            elif is_verified_seed:
                spref_X.append(xin)
                spref_w.append(ys_win)
                spref_l.append(sm.SEED_TO_IDX[l_seed])

    in_dim = sm.FUSED_IN_DIM if use_clap else sm.LEGACY_IN_DIM
    n_p = len(sm.PARAM_NAMES)
    return {
        "n_traj": len(keys),
        "n_gemini_v7_traj": n_gemini,
        "n_val_traj": len(val_keys),
        "n_val_songs": len(val_songs),
        "skipped_low_q": skipped_low_q,
        "tr_X": np.stack(tr_X).astype(np.float32) if tr_X else np.zeros((0, in_dim), dtype=np.float32),
        "tr_ys": np.array(tr_ys, dtype=np.int64),
        "tr_yp": np.stack(tr_yp).astype(np.float32) if tr_yp else np.zeros((0, n_p), dtype=np.float32),
        "tr_w": np.array(tr_w, dtype=np.float32),
        "tr_smask": np.array(tr_smask, dtype=np.float32),
        "va_X": np.stack(va_X).astype(np.float32) if va_X else np.zeros((0, in_dim), dtype=np.float32),
        "va_ys": np.array(va_ys, dtype=np.int64),
        "va_yp": np.stack(va_yp).astype(np.float32) if va_yp else np.zeros((0, n_p), dtype=np.float32),
        "va_smask": np.array(va_smask, dtype=np.float32),
        "va_stems": va_stems,
        "pref_X": np.stack(pref_X).astype(np.float32) if pref_X else np.zeros((0, in_dim), dtype=np.float32),
        "pref_w": np.stack(pref_w).astype(np.float32) if pref_w else np.zeros((0, n_p), dtype=np.float32),
        "pref_l": np.stack(pref_l).astype(np.float32) if pref_l else np.zeros((0, n_p), dtype=np.float32),
        "spref_X": np.stack(spref_X).astype(np.float32) if spref_X else np.zeros((0, in_dim), dtype=np.float32),
        "spref_w": np.array(spref_w, dtype=np.int64),
        "spref_l": np.array(spref_l, dtype=np.int64),
    }


def main(base_ckpt=CKPT_12, out_ckpt=CKPT_13, metrics_out=METRICS_13,
         traj_dirs=None, npz_path=NPZ_PATH, epochs=120, lr=2.5e-4, weight_decay=1e-2):
    t0 = time.perf_counter()
    traj_dirs = traj_dirs or [DEFAULT_TRAJ_DIR]
    ckpt = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    feat_mean, feat_std = ckpt["feat_mean"], ckpt["feat_std"]
    seed_vocab = ckpt["seed_vocab"]
    hidden = int(ckpt.get("hidden", 384))
    use_clap = bool(ckpt.get("use_clap", False))
    residual_params = bool(ckpt.get("residual_params", False))
    dropout = float(ckpt.get("dropout", 0.25 if use_clap else 0.15))
    in_dim = sm.FUSED_IN_DIM if use_clap else sm.LEGACY_IN_DIM

    syn = np.load(npz_path)
    X_raw, y_seed, y_params, kb_role = syn["X"], syn["y_seed"], syn["y_params"], syn["kb_role"]
    X_clap_syn = syn["X_clap"].astype(np.float32) if (use_clap and "X_clap" in syn.files) else None
    if use_clap and X_clap_syn is None:
        raise RuntimeError(f"Base checkpoint requires CLAP embeddings, but {npz_path} has no X_clap")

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
        if use_clap:
            return np.concatenate([Xn, X_clap_syn[idxs], kb_role[idxs]], axis=1).astype(np.float32)
        return np.concatenate([Xn, kb_role[idxs]], axis=1).astype(np.float32)

    X_syn_tr = torch.from_numpy(build_in(train_idx))
    ys_syn_tr = torch.from_numpy(y_seed[train_idx].astype(np.int64))
    yp_syn_tr = torch.from_numpy(y_params[train_idx].astype(np.float32))

    X_syn_va = torch.from_numpy(build_in(val_idx))
    ys_syn_va = torch.from_numpy(y_seed[val_idx].astype(np.int64))

    real = load_real_trajectories(feat_mean, feat_std, traj_dirs, use_clap=use_clap)
    print(
        f"Loaded {real['n_traj']} unique trajectories (gemini_v7={real['n_gemini_v7_traj']}, val={real['n_val_traj']}) -> "
        f"{len(real['tr_X'])} real train samples, {len(real['pref_X'])} param pref pairs, "
        f"{len(real['spref_X'])} cross-seed pref pairs (use_clap={use_clap})",
        flush=True,
    )
    if len(real["tr_X"]) == 0:
        raise RuntimeError("No real seed_sfz trajectories found for distillation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sm.VoiceConfigStudent(
        in_dim=in_dim, n_seeds=len(seed_vocab), n_params=len(sm.PARAM_NAMES),
        hidden=hidden, use_clap=use_clap, dropout=dropout,
        residual_params=residual_params, seed_vocab=seed_vocab,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05 if use_clap else 0.0)
    ce_none = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05 if use_clap else 0.0)
    reg_loss = nn.SmoothL1Loss()
    reg_none = nn.SmoothL1Loss(reduction="none")

    X_r = torch.from_numpy(real["tr_X"]).to(device)
    ys_r = torch.from_numpy(real["tr_ys"]).to(device)
    yp_r = torch.from_numpy(real["tr_yp"]).to(device)
    w_r = torch.from_numpy(real["tr_w"]).to(device)
    smask_r = torch.from_numpy(real["tr_smask"]).to(device)

    has_rval = len(real["va_X"]) > 0
    if has_rval:
        X_rv = torch.from_numpy(real["va_X"]).to(device)
        ys_rv = torch.from_numpy(real["va_ys"]).to(device)
        yp_rv = torch.from_numpy(real["va_yp"]).to(device)
        smask_rv = real["va_smask"]
        va_stems = real["va_stems"]

    has_pref = len(real["pref_X"]) > 0
    if has_pref:
        Xp = torch.from_numpy(real["pref_X"]).to(device)
        pw = torch.from_numpy(real["pref_w"]).to(device)
        pl = torch.from_numpy(real["pref_l"]).to(device)

    has_spref = len(real["spref_X"]) > 0
    if has_spref:
        Xsp = torch.from_numpy(real["spref_X"]).to(device)
        spw = torch.from_numpy(real["spref_w"]).to(device)
        spl = torch.from_numpy(real["spref_l"]).to(device)

    model.eval()
    with torch.no_grad():
        pre_s, pre_p = model(X_r)
        pre_real_mae = float(torch.abs(pre_p - yp_r).mean().item())
        vs_log, _ = model(X_syn_va.to(device))
        pre_syn_acc = float((vs_log.argmax(dim=1) == ys_syn_va.to(device)).float().mean().item()) * 100.0
        if has_rval:
            rvs_log, rvp = model(X_rv)
            v_corr0 = (rvs_log.argmax(dim=1) == ys_rv).cpu().numpy()
            v_idx0 = np.where(smask_rv > 0.5)[0]
            pre_rval_acc = float(v_corr0[v_idx0].mean() * 100.0) if len(v_idx0) > 0 else float(v_corr0.mean() * 100.0)
            pre_rval_mae = float(torch.abs(rvp - yp_rv).mean().item())
        else:
            pre_rval_acc, pre_rval_mae = 0.0, pre_real_mae

    # Anchor base checkpoint weights for L2-SP regularization so distillation preserves 85%+ CLAP generalization
    base_params_snap = {k: v.detach().clone().to(device) for k, v in model.named_parameters()}
    slow_params, fast_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("clap_stem.") or name.startswith("seed_head."):
            slow_params.append(p)
        else:
            fast_params.append(p)
    opt = torch.optim.AdamW([
        {"params": slow_params, "lr": lr * 0.20, "weight_decay": weight_decay * 2.0},
        {"params": fast_params, "lr": lr, "weight_decay": weight_decay},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    syn_loader = DataLoader(TensorDataset(X_syn_tr, ys_syn_tr, yp_syn_tr), batch_size=64, shuffle=True)

    best_score = float("inf")
    best_state = None
    best_stats = {}
    n_real = len(X_r)
    real_bs = min(32, n_real)

    # Inverse-sqrt class-balanced sampling probabilities so scarce & new seeds get fair representation
    cls_counts = np.bincount(real["tr_ys"], minlength=len(seed_vocab)).astype(np.float64)
    sample_probs = np.array([1.0 / np.sqrt(max(1.0, cls_counts[c])) for c in real["tr_ys"]], dtype=np.float64)
    sample_probs /= sample_probs.sum()
    sample_probs_t = torch.from_numpy(sample_probs.astype(np.float32)).to(device)

    def _jitter(x_t, ac_std=0.06, clap_std=0.025):
        noise = torch.zeros_like(x_t)
        noise[:, :sm.ACOUSTIC_DIM] = torch.randn_like(x_t[:, :sm.ACOUSTIC_DIM]) * ac_std
        if use_clap:
            noise[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM] = torch.randn_like(
                x_t[:, sm.ACOUSTIC_DIM:sm.ACOUSTIC_DIM + sm.CLAP_DIM]
            ) * clap_std
        return x_t + noise

    for ep in range(1, epochs + 1):
        model.train()
        for bx, bys, byp in syn_loader:
            bx, bys, byp = bx.to(device), bys.to(device), byp.to(device)
            opt.zero_grad()
            s_log, p_pred = model(_jitter(bx, ac_std=0.04, clap_std=0.015), seed_idx=bys if residual_params else None)
            loss_syn = ce_loss(s_log, bys) + 2.0 * reg_loss(p_pred, byp)

            # Class-balanced mini-batch of real trajectories with jitter (eliminates memorization)
            r_idx = torch.multinomial(sample_probs_t, real_bs, replacement=True)
            sr_log, pr_pred = model(_jitter(X_r[r_idx], ac_std=0.06, clap_std=0.025), seed_idx=ys_r[r_idx] if residual_params else None)
            l_ce = ce_none(sr_log, ys_r[r_idx]) * smask_r[r_idx]
            l_reg = reg_none(pr_pred, yp_r[r_idx]).mean(dim=1)
            loss_real = torch.mean(w_r[r_idx] * (l_ce + 2.5 * l_reg))

            loss_pref = torch.tensor(0.0, device=device)
            if has_pref:
                p_idx = torch.randint(0, len(Xp), (min(24, len(Xp)),), device=device)
                _, pp = model(_jitter(Xp[p_idx], ac_std=0.04, clap_std=0.015))
                d_win = torch.mean(torch.abs(pp - pw[p_idx]), dim=1)
                d_lose = torch.mean(torch.abs(pp - pl[p_idx]), dim=1)
                loss_pref = torch.mean(torch.relu(d_win - d_lose + 0.05))

            loss_spref = torch.tensor(0.0, device=device)
            if has_spref:
                sp_log, _ = model(Xsp)
                win_logit = sp_log.gather(1, spw.unsqueeze(1)).squeeze(1)
                lose_logit = sp_log.gather(1, spl.unsqueeze(1)).squeeze(1)
                loss_spref = torch.mean(torch.relu(1.5 - (win_logit - lose_logit)))

            # L2-SP anchor toward pretrained base weights (prevents forgetting CLAP seed boundaries)
            loss_sp = torch.tensor(0.0, device=device)
            for name, p in model.named_parameters():
                if name.startswith("clap_stem.") or name.startswith("seed_head."):
                    loss_sp = loss_sp + torch.mean((p - base_params_snap[name]) ** 2)

            loss = 1.2 * loss_syn + 1.8 * loss_real + 0.7 * loss_pref + 1.0 * loss_spref + 1.5 * loss_sp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vs_log, _ = model(X_syn_va.to(device))
            syn_acc = float((vs_log.argmax(dim=1) == ys_syn_va.to(device)).float().mean().item()) * 100.0
            _, pr_eval = model(X_r)
            real_mae = float(torch.abs(pr_eval - yp_r).mean().item())
            if has_rval:
                rvs_log, rvp = model(X_rv)
                v_preds = rvs_log.argmax(dim=1)
                v_correct = (v_preds == ys_rv).cpu().numpy()
                v_idx = np.where(smask_rv > 0.5)[0]
                rval_acc = float(v_correct[v_idx].mean() * 100.0) if len(v_idx) > 0 else float(v_correct.mean() * 100.0)
                rval_mae = float(torch.abs(rvp - yp_rv).mean().item())
                # Pure held-out validation selection balancing seed accuracy and param MAE
                sel_metric = rval_mae - 0.25 * (rval_acc / 100.0)
            else:
                rval_acc, rval_mae = 0.0, real_mae
                sel_metric = real_mae

        if syn_acc >= 95.0 and sel_metric < best_score:
            best_score = sel_metric
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            per_stem_val = {}
            if has_rval:
                abs_err = torch.abs(rvp - yp_rv).mean(dim=1).cpu().numpy()
                for st_name in ("bass", "guitar", "piano", "other"):
                    s_idxs = [i for i, st in enumerate(va_stems) if st == st_name]
                    if s_idxs:
                        sv_idxs = [i for i in s_idxs if smask_rv[i] > 0.5]
                        per_stem_val[st_name] = {
                            "n": len(s_idxs),
                            "seed_acc_pct": round(float(v_correct[sv_idxs].mean() * 100.0), 1) if sv_idxs else None,
                            "param_mae": round(float(abs_err[s_idxs].mean()), 4),
                        }
            best_stats = {
                "best_epoch": ep,
                "post_syn_val_acc_pct": round(syn_acc, 2),
                "post_real_param_mae_norm": round(real_mae, 4),
                "post_real_val_seed_acc_pct": round(rval_acc, 2),
                "post_real_val_param_mae_norm": round(rval_mae, 4),
                "per_stem_val": per_stem_val,
            }

        if ep % 30 == 0 or ep == epochs:
            print(
                f"  epoch {ep:3d}/{epochs} | syn_acc={syn_acc:.1f}% | "
                f"real_mae={real_mae:.4f} | rval_acc={rval_acc:.1f}% rval_mae={rval_mae:.4f}",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    torch.save({
        "model_state": best_state or {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "seed_vocab": seed_vocab,
        "param_names": sm.PARAM_NAMES,
        "hidden": hidden,
        "use_clap": use_clap,
        "residual_params": residual_params,
        "in_dim": in_dim,
        "dropout": dropout,
        "stats": best_stats,
    }, out_ckpt)

    metrics = {
        "device": str(device),
        "use_clap": use_clap,
        "residual_params": residual_params,
        "n_seeds": len(seed_vocab),
        "in_dim": in_dim,
        "base_ckpt": os.path.basename(base_ckpt),
        "n_trajectories": real["n_traj"],
        "n_gemini_v7_trajectories": real["n_gemini_v7_traj"],
        "n_val_trajectories": real["n_val_traj"],
        "n_val_songs": real["n_val_songs"],
        "skipped_low_quality": real["skipped_low_q"],
        "n_real_samples": int(len(real["tr_X"])),
        "n_pref_pairs": int(len(real["pref_X"])),
        "n_cross_seed_pref_pairs": int(len(real["spref_X"])),
        "pre_syn_val_acc_pct": round(pre_syn_acc, 2),
        "pre_real_param_mae_norm": round(pre_real_mae, 4),
        "pre_real_val_seed_acc_pct": round(pre_rval_acc, 2),
        "pre_real_val_param_mae_norm": round(pre_rval_mae, 4),
        **best_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint": os.path.abspath(out_ckpt),
    }
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Distill VoiceConfigStudent on real teacher trajectories.")
    ap.add_argument("--base-ckpt", default=CKPT_12)
    ap.add_argument("--out-ckpt", default=CKPT_13)
    ap.add_argument("--metrics-out", default=METRICS_13)
    ap.add_argument("--npz", default=NPZ_PATH)
    ap.add_argument("--traj-dirs", default=DEFAULT_TRAJ_DIR)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    args = ap.parse_args()
    dirs = [d.strip() for d in args.traj_dirs.split(",") if d.strip()]
    main(
        base_ckpt=args.base_ckpt,
        out_ckpt=args.out_ckpt,
        metrics_out=args.metrics_out,
        traj_dirs=dirs,
        npz_path=args.npz,
        epochs=args.epochs,
        lr=args.lr,
    )
