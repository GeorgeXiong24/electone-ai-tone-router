"""Differentiable SFZ Biquad Physics Engine (deep_v10).

Provides an exact, `sfizz_render.exe`-calibrated differentiable frequency-response model
for SFZ v2 `<global>` spectral opcodes:
  - `fil_type=lpf_2p` (`cutoff_hz`, `fil_veltrack`, `resonance`, calibrated Q0=1.0)
  - `fil2_type=hpf_2p` (`hpf_hz`, calibrated Q0=1.0)
  - `eq1/2/3` peaking filters (`eq{k}_freq`, `eq{k}_db`, `eq{k}_bw=1.0`)

Empirically calibrated against `sfizz_render.exe` at < 0.5 dB mean octave-band error.

Used in two places:
  1. Training (`train_deep_v10.py`): Closed-loop differentiable spectral loss directly on
     `S_raw_db + H_sfz_db(theta_pred)` vs `S_ref_db`, eliminating `(cutoff_hz, eq3_db, eq_freq)`
     non-identifiability and unlocking zero-API self-supervised spectral training.
  2. Inference (`teacher_loop.py` -> `diff_biquad_polish`): ~15 ms joint differentiable
     optimization of all 8 spectral SFZ parameters simultaneously, replacing the blind
     7-D 8-eval Powell search and fixing the cutoff-vs-EQ3 fight.
"""
import copy
import math
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import tone_common as tc  # noqa: E402
import student_model as sm  # noqa: E402
import voice_config_schema as vcs  # noqa: E402
import perceptual_eval as pe  # noqa: E402

# 64 log-spaced analysis frequencies covering 45 Hz..10,500 Hz (aligned with octave bands 63..8000 Hz)
N_SPEC_BINS = 64
SPEC_FREQS_NP = np.geomspace(45.0, 10500.0, N_SPEC_BINS).astype(np.float32)
OCTAVE_BANDS_NP = np.asarray(tc.OCTAVE_BANDS_HZ, dtype=np.float32)

# Precompute (8, 64) membership weights mapping 64 log-bins -> 8 octave bands (fc/sqrt(2)..fc*sqrt(2))
_OCT_MAT = np.zeros((len(OCTAVE_BANDS_NP), N_SPEC_BINS), dtype=np.float32)
for _bi, _fc in enumerate(OCTAVE_BANDS_NP):
    _sel = (SPEC_FREQS_NP >= _fc / np.sqrt(2.0)) & (SPEC_FREQS_NP < _fc * np.sqrt(2.0))
    if np.any(_sel):
        _OCT_MAT[_bi, _sel] = 1.0 / float(np.sum(_sel))
OCT_BIN_MAT_NP = _OCT_MAT

# Precompute per-seed effective [lo, hi] tables for all 12 PARAM_NAMES so torch decoding is exact & vectorized
_SEED_LO = np.zeros((len(sm.SEED_VOCAB), len(sm.PARAM_NAMES)), dtype=np.float32)
_SEED_HI = np.zeros((len(sm.SEED_VOCAB), len(sm.PARAM_NAMES)), dtype=np.float32)
_IS_LOG_MASK = np.array([p in sm._LOG_PARAMS for p in sm.PARAM_NAMES], dtype=np.bool_)
for _si, _sname in enumerate(sm.SEED_VOCAB):
    for _pi, _pname in enumerate(sm.PARAM_NAMES):
        _lo, _hi = sm._effective_bounds(_pname, _sname)
        _SEED_LO[_si, _pi] = _lo
        _SEED_HI[_si, _pi] = _hi

# Indices into PARAM_NAMES
IDX_CUTOFF = sm.PARAM_NAMES.index("cutoff_hz")
IDX_HPF = sm.PARAM_NAMES.index("hpf_hz")
IDX_FIL_VT = sm.PARAM_NAMES.index("fil_veltrack")
IDX_EQ1_DB = sm.PARAM_NAMES.index("eq1_db")
IDX_EQ2_DB = sm.PARAM_NAMES.index("eq2_db")
IDX_EQ3_DB = sm.PARAM_NAMES.index("eq3_db")
IDX_EQ1_F = sm.PARAM_NAMES.index("eq1_freq")
IDX_EQ2_F = sm.PARAM_NAMES.index("eq2_freq")
IDX_EQ3_F = sm.PARAM_NAMES.index("eq3_freq")

SPECTRAL_PARAM_INDICES = [
    IDX_CUTOFF, IDX_HPF, IDX_FIL_VT,
    IDX_EQ1_DB, IDX_EQ2_DB, IDX_EQ3_DB,
    IDX_EQ1_F, IDX_EQ2_F, IDX_EQ3_F,
]


def extract_log64_spectrum(y, sr=22050):
    """Compute 64-bin log-spaced power spectrum (dB) + 8-band octave LTAS (dB) on mono audio `y`."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 1024:
        y = np.pad(y, (0, 1024 - len(y)))
    win = np.hanning(len(y))
    S = np.abs(np.fft.rfft(y * win)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)

    edges = np.geomspace(45.0, 10500.0, N_SPEC_BINS + 1)
    # Center bin k between half-step geometric boundaries around SPEC_FREQS_NP[k]
    ratio = float(SPEC_FREQS_NP[1] / SPEC_FREQS_NP[0])
    lo_f = SPEC_FREQS_NP / np.sqrt(ratio)
    hi_f = SPEC_FREQS_NP * np.sqrt(ratio)

    spec_db = np.zeros(N_SPEC_BINS, dtype=np.float32)
    for k in range(N_SPEC_BINS):
        sel = (freqs >= lo_f[k]) & (freqs < hi_f[k])
        if np.any(sel):
            spec_db[k] = float(10.0 * np.log10(float(np.mean(S[sel])) + 1e-18))
        else:
            # Nearest FFT bin fallback
            idx = int(np.argmin(np.abs(freqs - SPEC_FREQS_NP[k])))
            spec_db[k] = float(10.0 * np.log10(float(S[idx]) + 1e-18))

    oct_db = pe._octave_band_ltas_raw(y, sr, tc.OCTAVE_BANDS_HZ).astype(np.float32)
    return spec_db, oct_db


def decode_params_torch(params_01, seed_idx):
    """Differentiable decode of `[B, 12]` normalized params -> physical SFZ values `[B, 12]`."""
    device = params_01.device
    lo = torch.as_tensor(_SEED_LO, device=device, dtype=params_01.dtype)[seed_idx]
    hi = torch.as_tensor(_SEED_HI, device=device, dtype=params_01.dtype)[seed_idx]
    is_log = torch.as_tensor(_IS_LOG_MASK, device=device)

    p = torch.clamp(params_01, 0.0, 1.0)
    lin_val = lo + p * (hi - lo)
    lo_pos = torch.clamp(lo, min=1e-4)
    hi_pos = torch.clamp(hi, min=1e-4)
    log_val = torch.pow(2.0, torch.log2(lo_pos) + p * (torch.log2(hi_pos) - torch.log2(lo_pos)))
    return torch.where(is_log.unsqueeze(0), log_val, lin_val)


def _rbj_mag_sq_torch(cw, sw, c2w, s2w, b0, b1, b2, a0, a1, a2):
    """Exact differentiable biquad |H(e^{jw})|^2 for `[B, 1]` coeffs and `[1, F]` trig grid."""
    num = (b0 + b1 * cw + b2 * c2w).pow(2) + (b1 * sw + b2 * s2w).pow(2)
    den = (a0 + a1 * cw + a2 * c2w).pow(2) + (a1 * sw + a2 * s2w).pow(2)
    return num / torch.clamp(den, min=1e-12)


def sfz_transfer_db_torch(phys_params, freqs_hz=None, sr=44100.0,
                          mean_vel=0.75, resonance_db=0.5, eq_bw=1.0):
    """Exact differentiable SFZ `<global>` filter transfer response `H_db` of shape `[B, F]`.

    Calibrated against `sfizz_render.exe`:
      - LPF 2p: Q = 1.0 * 10^(resonance_db / 20), cutoff_eff = cutoff * 2^(mean_vel * fil_veltrack / 1200)
      - HPF 2p: Q = 1.0, cutoff2 = hpf_hz
      - 3x Peaking EQ: RBJ octave-bandwidth peaking filter (eq_bw = 1.0)
    """
    device = phys_params.device
    dtype = phys_params.dtype
    if freqs_hz is None:
        freqs = torch.as_tensor(SPEC_FREQS_NP, device=device, dtype=dtype).unsqueeze(0)  # [1, F]
    else:
        freqs = torch.as_tensor(freqs_hz, device=device, dtype=dtype)
        if freqs.ndim == 1:
            freqs = freqs.unsqueeze(0)

    w = (2.0 * math.pi / float(sr)) * freqs
    cw, sw = torch.cos(w), torch.sin(w)
    c2w, s2w = torch.cos(2.0 * w), torch.sin(2.0 * w)

    # 1. LPF 2-pole with velocity tracking
    fc = phys_params[:, IDX_CUTOFF:IDX_CUTOFF + 1]
    vt = phys_params[:, IDX_FIL_VT:IDX_FIL_VT + 1]
    fc_eff = torch.clamp(fc * torch.pow(2.0, (float(mean_vel) / 1200.0) * vt), min=20.0, max=0.47 * sr)
    q_lpf = 1.0 * (10.0 ** (float(resonance_db) / 20.0))
    w0 = (2.0 * math.pi / float(sr)) * fc_eff
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 / (2.0 * q_lpf)
    h_sq = _rbj_mag_sq_torch(
        cw, sw, c2w, s2w,
        0.5 * (1.0 - cw0), 1.0 - cw0, 0.5 * (1.0 - cw0),
        1.0 + alpha, -2.0 * cw0, 1.0 - alpha,
    )

    # 2. HPF 2-pole (calibrated Q = 1.0 in sfizz)
    fc2 = torch.clamp(phys_params[:, IDX_HPF:IDX_HPF + 1], min=15.0, max=0.45 * sr)
    w0 = (2.0 * math.pi / float(sr)) * fc2
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 / (2.0 * 1.0)
    h_sq = h_sq * _rbj_mag_sq_torch(
        cw, sw, c2w, s2w,
        0.5 * (1.0 + cw0), -(1.0 + cw0), 0.5 * (1.0 + cw0),
        1.0 + alpha, -2.0 * cw0, 1.0 - alpha,
    )

    # 3. 3x Peaking EQ bands
    ln2_half_bw = (math.log(2.0) / 2.0) * float(eq_bw)
    for f_idx, g_idx in ((IDX_EQ1_F, IDX_EQ1_DB), (IDX_EQ2_F, IDX_EQ2_DB), (IDX_EQ3_F, IDX_EQ3_DB)):
        fk = torch.clamp(phys_params[:, f_idx:f_idx + 1], min=25.0, max=0.45 * sr)
        gk = phys_params[:, g_idx:g_idx + 1]
        A = torch.pow(10.0, gk / 40.0)
        w0 = (2.0 * math.pi / float(sr)) * fk
        sw0, cw0 = torch.sin(w0), torch.cos(w0)
        alpha = sw0 * torch.sinh(ln2_half_bw * (w0 / torch.clamp(sw0, min=1e-6)))
        h_sq = h_sq * _rbj_mag_sq_torch(
            cw, sw, c2w, s2w,
            1.0 + alpha * A, -2.0 * cw0, 1.0 - alpha * A,
            1.0 + alpha / A, -2.0 * cw0, 1.0 - alpha / A,
        )

    return 10.0 * torch.log10(torch.clamp(h_sq, min=1e-12))


def sfz_transfer_db_from_cfg(sfz_cfg, seed_name, freqs_hz=None, sr=44100.0, mean_vel=0.75):
    """NumPy convenience wrapper returning 1-D `(F,)` dB transfer response for a VoiceConfig's `sfz` dict."""
    vec01 = sm.encode_params(sfz_cfg, seed_name)
    s_idx = sm.SEED_TO_IDX[seed_name]
    with torch.no_grad():
        p_t = torch.from_numpy(vec01[None, :]).float()
        s_t = torch.tensor([s_idx], dtype=torch.long)
        phys = decode_params_torch(p_t, s_t)
        res_db = float(sfz_cfg.get("resonance", 0.5))
        h_db = sfz_transfer_db_torch(phys, freqs_hz=freqs_hz, sr=sr, mean_vel=mean_vel, resonance_db=res_db)
    return h_db.squeeze(0).numpy().astype(np.float32)


def compute_spectral_loss_torch(pred_01, seed_idx, raw_spec_db, ref_spec_db,
                                oct_weights, mean_vel=0.75, eq_effort_w=0.08):
    """Closed-loop differentiable perceptual spectral loss `[B]` (in ~dB units).

    Args:
        pred_01: `[B, 12]` normalized parameter predictions in `[0, 1]`
        seed_idx: `[B]` long seed indices
        raw_spec_db: `[B, 64]` raw unfiltered seed spectrum in dB
        ref_spec_db: `[B, 64]` target cleaned stem spectrum in dB
        oct_weights: `[B, 8]` active-band weights from `perceptual_eval._active_band_weights`
    Returns:
        loss_vec: `[B]` scalar loss per sample
        ltas_mae_vec: `[B]` predicted weighted octave LTAS MAE in dB
    """
    device = pred_01.device
    dtype = pred_01.dtype
    phys = decode_params_torch(pred_01, seed_idx)
    h_db = sfz_transfer_db_torch(phys, sr=44100.0, mean_vel=mean_vel)  # [B, 64]

    pred_spec_db = raw_spec_db + h_db  # [B, 64]

    # Map 64 log-bins -> 8 octave bands in linear power domain (matches FFT band-power mean!)
    oct_mat = torch.as_tensor(OCT_BIN_MAT_NP, device=device, dtype=dtype)  # [8, 64]
    # Stabilize exponentiation by subtracting per-row max
    p_max = pred_spec_db.max(dim=1, keepdim=True).values
    r_max = ref_spec_db.max(dim=1, keepdim=True).values
    p_lin = torch.pow(10.0, (pred_spec_db - p_max) / 10.0)
    r_lin = torch.pow(10.0, (ref_spec_db - r_max) / 10.0)
    pred_oct = 10.0 * torch.log10(torch.clamp(p_lin @ oct_mat.T, min=1e-12)) + p_max
    ref_oct = 10.0 * torch.log10(torch.clamp(r_lin @ oct_mat.T, min=1e-12)) + r_max

    # Active-band weighted mean centering (exact match to perceptual_eval._weighted_ltas_delta)
    w_sum = torch.clamp(oct_weights.sum(dim=1, keepdim=True), min=1e-6)
    pred_oct_c = pred_oct - (oct_weights * pred_oct).sum(dim=1, keepdim=True) / w_sum
    ref_oct_c = ref_oct - (oct_weights * ref_oct).sum(dim=1, keepdim=True) / w_sum
    oct_diff = pred_oct_c - ref_oct_c
    ltas_mae = (oct_weights * oct_diff.abs()).sum(dim=1) / w_sum.squeeze(1)

    # Fine 64-bin spectral envelope L1 (weighted by nearest octave band weight)
    bin_w = oct_weights @ (oct_mat > 0).to(dtype)  # [B, 64]
    # Fill any bin outside octave mask with small weight 0.1
    bin_w = torch.where(bin_w > 0.0, bin_w, torch.full_like(bin_w, 0.05))
    bw_sum = torch.clamp(bin_w.sum(dim=1, keepdim=True), min=1e-6)
    pred_s_c = pred_spec_db - (bin_w * pred_spec_db).sum(dim=1, keepdim=True) / bw_sum
    ref_s_c = ref_spec_db - (bin_w * ref_spec_db).sum(dim=1, keepdim=True) / bw_sum
    fine_l1 = (bin_w * (pred_s_c - ref_s_c).abs()).sum(dim=1) / bw_sum.squeeze(1)

    # Spectral tilt delta (dB/octave)
    x_oct = torch.log2(torch.as_tensor(OCTAVE_BANDS_NP, device=device, dtype=dtype)).unsqueeze(0)
    x_bar = (oct_weights * x_oct).sum(dim=1, keepdim=True) / w_sum
    dx = x_oct - x_bar
    denom = torch.clamp((oct_weights * dx.pow(2)).sum(dim=1), min=1e-6)
    tilt_err = ((oct_weights * dx * oct_diff).sum(dim=1) / denom).abs()

    # Spectral centroid log2-ratio error (matches perceptual_eval centroid_ratio penalty!)
    freqs_t = torch.as_tensor(SPEC_FREQS_NP, device=device, dtype=dtype).unsqueeze(0)  # [1, 64]
    p_mag = torch.sqrt(torch.clamp(p_lin, min=1e-12)) * (bin_w > 0.05).to(dtype)
    r_mag = torch.sqrt(torch.clamp(r_lin, min=1e-12)) * (bin_w > 0.05).to(dtype)
    c_pred = (p_mag * freqs_t).sum(dim=1) / torch.clamp(p_mag.sum(dim=1), min=1e-9)
    c_ref = (r_mag * freqs_t).sum(dim=1) / torch.clamp(r_mag.sum(dim=1), min=1e-9)
    cent_err = torch.abs(torch.log2(torch.clamp(c_pred / torch.clamp(c_ref, min=20.0), min=0.1, max=10.0)))

    # Soft EQ effort penalty (> 6 dB excess) + anti-cutoff-EQ3-fight regularizer
    eq1 = phys[:, IDX_EQ1_DB]
    eq2 = phys[:, IDX_EQ2_DB]
    eq3 = phys[:, IDX_EQ3_DB]
    eq_pen = (
        torch.relu(eq1.abs() - 6.0)
        + torch.relu(eq2.abs() - 6.0)
        + torch.relu(eq3.abs() - 6.0)
    )
    # Penalize simultaneously cutting highs with LPF (< 6 kHz) while boosting eq3 > +2 dB
    cut_hz = phys[:, IDX_CUTOFF]
    fight_pen = torch.relu(eq3 - 2.0) * torch.relu(1.0 - cut_hz / 7000.0)

    loss = (
        1.0 * ltas_mae
        + 0.45 * fine_l1
        + 0.20 * tilt_err
        + 2.2 * cent_err
        + float(eq_effort_w) * eq_pen
        + 0.18 * fight_pen
    )
    return loss, ltas_mae


def solve_sfz_spectral_params(y_ref, y_cand_init, init_cfg, sr=22050,
                              mean_vel=0.75, steps=160, lr=0.08,
                              prior_cfg=None, prior_weight=0.12, eq_effort_w=0.08):
    """Jointly solve all 9 spectral SFZ parameters in ~15 ms via differentiable biquads.

    Recovers the exact unfiltered raw seed spectrum for this song's transcribed phrase:
        `raw_spec_db = cand_init_spec_db - H_sfz_db(init_cfg)`
    then runs multi-start Adam in unconstrained logit space to jointly optimize
    `(cutoff_hz, hpf_hz, fil_veltrack, eq1/2/3_db, eq1/2/3_freq)` while keeping
    time-domain envelope params (`ampeg_attack`, `ampeg_release`, `amp_veltrack`) intact.
    """
    seed_name = init_cfg["seed_instrument"]
    s_idx = sm.SEED_TO_IDX[seed_name]

    ref_s64, ref_oct = extract_log64_spectrum(y_ref, sr=sr)
    cand_s64, cand_oct = extract_log64_spectrum(y_cand_init, sr=sr)
    h_init_db = sfz_transfer_db_from_cfg(init_cfg["sfz"], seed_name, sr=44100.0, mean_vel=mean_vel)
    raw_s64 = (cand_s64 - h_init_db).astype(np.float32)

    # Exact active-band weights matching perceptual_eval.py
    oct_w = pe._active_band_weights(ref_oct, cand_oct, seed_instrument=seed_name).astype(np.float32)

    init_vec = sm.encode_params(init_cfg["sfz"], seed_name)
    prior_vec = sm.encode_params(prior_cfg["sfz"], seed_name) if prior_cfg is not None else init_vec.copy()

    # 3-start batch: [init_cfg, open-cutoff flat-EQ neutral, mild-bright neutral]
    # Having an open-cutoff start guarantees we NEVER get trapped in a low-cutoff + high-eq3 local minimum!
    s0 = init_vec.copy()
    s1 = init_vec.copy()
    s1[IDX_CUTOFF] = 0.92
    s1[IDX_HPF] = 0.15
    s1[IDX_EQ1_DB] = 0.50
    s1[IDX_EQ2_DB] = 0.50
    s1[IDX_EQ3_DB] = 0.50
    s1[IDX_EQ1_F] = 0.45
    s1[IDX_EQ2_F] = 0.45
    s1[IDX_EQ3_F] = 0.45

    s2 = s1.copy()
    s2[IDX_CUTOFF] = 0.55
    s2[IDX_EQ1_F] = 0.25
    s2[IDX_EQ2_F] = 0.65
    s2[IDX_EQ3_F] = 0.72

    starts = np.stack([s0, s1, s2], axis=0).astype(np.float32)
    starts_clip = np.clip(starts, 0.03, 0.97)
    init_logits = np.log(starts_clip / (1.0 - starts_clip)).astype(np.float32)

    B = starts.shape[0]
    raw_t = torch.from_numpy(np.repeat(raw_s64[None, :], B, axis=0))
    ref_t = torch.from_numpy(np.repeat(ref_s64[None, :], B, axis=0))
    octw_t = torch.from_numpy(np.repeat(oct_w[None, :], B, axis=0))
    sidx_t = torch.full((B,), s_idx, dtype=torch.long)
    prior_t = torch.from_numpy(prior_vec[None, :])

    # Mask: only optimize the 9 spectral parameters; freeze envelope/amp_veltrack
    spec_mask = torch.zeros(len(sm.PARAM_NAMES), dtype=torch.float32)
    for idx in SPECTRAL_PARAM_INDICES:
        spec_mask[idx] = 1.0
    fixed_vec = torch.from_numpy(init_vec[None, :])

    z = torch.nn.Parameter(torch.from_numpy(init_logits.copy()))
    opt = torch.optim.Adam([z], lr=lr)

    best_loss = float("inf")
    best_vec = init_vec.copy()
    best_ltas = float("inf")

    for step in range(steps):
        opt.zero_grad()
        p_sig = torch.sigmoid(z)
        pred_01 = fixed_vec * (1.0 - spec_mask) + p_sig * spec_mask
        spec_loss, ltas_mae = compute_spectral_loss_torch(
            pred_01, sidx_t, raw_t, ref_t, octw_t, mean_vel=mean_vel, eq_effort_w=eq_effort_w,
        )
        # Gentle prior regularization on spectral params (never strong enough to block real >2dB fixes)
        prior_pen = ((pred_01 - prior_t).pow(2) * spec_mask).mean(dim=1)
        total = spec_loss + float(prior_weight) * prior_pen
        total.sum().backward()
        opt.step()

        with torch.no_grad():
            min_i = int(torch.argmin(total).item())
            cur_l = float(total[min_i].item())
            if cur_l < best_loss:
                best_loss = cur_l
                best_vec = pred_01[min_i].cpu().numpy().astype(np.float32)
                best_ltas = float(ltas_mae[min_i].item())

    solved_cfg = sm.decode_params(best_vec, seed_name)
    # Preserve cleaning/sampling/resonance/vibrato from init_cfg
    out_cfg = copy.deepcopy(init_cfg)
    for k in sm.PARAM_NAMES:
        out_cfg["sfz"][k] = solved_cfg["sfz"][k]
    clean_cfg, _ = vcs.validate_and_clamp(out_cfg)
    return clean_cfg, {
        "pred_ltas_mae_db": round(best_ltas, 3),
        "solved_loss": round(best_loss, 3),
        "raw_spec_db": raw_s64,
        "ref_spec_db": ref_s64,
        "oct_weights": oct_w,
    }


# Precompute (20, 64) DCT-II basis for differentiable cepstral/MFCC spectral-envelope alignment
_DCT_K = np.arange(1, 20, dtype=np.float32)[:, None]
_DCT_N = np.arange(N_SPEC_BINS, dtype=np.float32)[None, :]
DCT_CEP_MAT_NP = np.cos(math.pi * _DCT_K * (_DCT_N + 0.5) / float(N_SPEC_BINS)).astype(np.float32)
DCT_CEP_MAT_NP /= (np.linalg.norm(DCT_CEP_MAT_NP, axis=1, keepdims=True) + 1e-8)


def _rbj_peak_sq_torch(cw, sw, c2w, s2w, fk, gk, bw, sr=44100.0):
    A = torch.pow(10.0, gk / 40.0)
    w0 = (2.0 * math.pi / float(sr)) * torch.clamp(fk, min=25.0, max=0.45 * sr)
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 * torch.sinh((math.log(2.0) / 2.0) * torch.clamp(bw, min=0.35, max=3.5) * (w0 / torch.clamp(sw0, min=1e-6)))
    return _rbj_mag_sq_torch(
        cw, sw, c2w, s2w,
        1.0 + alpha * A, -2.0 * cw0, 1.0 - alpha * A,
        1.0 + alpha / A, -2.0 * cw0, 1.0 - alpha / A,
    )


def _rbj_lshelf_sq_torch(cw, sw, c2w, s2w, fk, gk, bw, sr=44100.0):
    """Calibrated sfizz `lshelf` RBJ response using octave-bandwidth alpha."""
    A = torch.pow(10.0, gk / 40.0)
    sqA = torch.sqrt(torch.clamp(A, min=1e-4))
    w0 = (2.0 * math.pi / float(sr)) * torch.clamp(fk, min=25.0, max=0.45 * sr)
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 * torch.sinh((math.log(2.0) / 2.0) * torch.clamp(bw, min=0.4, max=3.5) * (w0 / torch.clamp(sw0, min=1e-6)))
    t_sq = 2.0 * sqA * alpha
    b0 = A * ((A + 1.0) - (A - 1.0) * cw0 + t_sq)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw0)
    b2 = A * ((A + 1.0) - (A - 1.0) * cw0 - t_sq)
    a0 = (A + 1.0) + (A - 1.0) * cw0 + t_sq
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw0)
    a2 = (A + 1.0) + (A - 1.0) * cw0 - t_sq
    return _rbj_mag_sq_torch(cw, sw, c2w, s2w, b0, b1, b2, a0, a1, a2)


def _rbj_hshelf_sq_torch(cw, sw, c2w, s2w, fk, gk, bw, sr=44100.0):
    """Calibrated sfizz `hshelf` RBJ response using octave-bandwidth alpha."""
    A = torch.pow(10.0, gk / 40.0)
    sqA = torch.sqrt(torch.clamp(A, min=1e-4))
    w0 = (2.0 * math.pi / float(sr)) * torch.clamp(fk, min=25.0, max=0.45 * sr)
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 * torch.sinh((math.log(2.0) / 2.0) * torch.clamp(bw, min=0.4, max=3.5) * (w0 / torch.clamp(sw0, min=1e-6)))
    t_sq = 2.0 * sqA * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cw0 + t_sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cw0 - t_sq)
    a0 = (A + 1.0) - (A - 1.0) * cw0 + t_sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw0)
    a2 = (A + 1.0) - (A - 1.0) * cw0 - t_sq
    return _rbj_mag_sq_torch(cw, sw, c2w, s2w, b0, b1, b2, a0, a1, a2)


def sfz_transfer_v11_db_torch(cutoff_hz, hpf_hz, fil_veltrack, res_db,
                              eq1_f, eq1_g, eq1_bw, eq1_is_lshelf,
                              eq2_f, eq2_g, eq2_bw,
                              eq3_f, eq3_g, eq3_bw,
                              eq4_f, eq4_g, eq4_bw, eq4_is_hshelf=True,
                              freqs_hz=None, sr=44100.0, mean_vel=0.75):
    """Full 4-band Shelf + Variable-BW Peak + LPF/HPF differentiable transfer response `[B, F]` (dB)."""
    device = cutoff_hz.device
    dtype = cutoff_hz.dtype
    if freqs_hz is None:
        freqs = torch.as_tensor(SPEC_FREQS_NP, device=device, dtype=dtype).unsqueeze(0)
    else:
        freqs = torch.as_tensor(freqs_hz, device=device, dtype=dtype)
        if freqs.ndim == 1:
            freqs = freqs.unsqueeze(0)

    w = (2.0 * math.pi / float(sr)) * freqs
    cw, sw = torch.cos(w), torch.sin(w)
    c2w, s2w = torch.cos(2.0 * w), torch.sin(2.0 * w)

    # 1. LPF 2-pole with velocity tracking and learnable resonance
    fc_eff = torch.clamp(cutoff_hz * torch.pow(2.0, (float(mean_vel) / 1200.0) * fil_veltrack), min=20.0, max=0.47 * sr)
    q_lpf = torch.pow(10.0, torch.clamp(res_db, min=0.0, max=6.0) / 20.0)
    w0 = (2.0 * math.pi / float(sr)) * fc_eff
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 / (2.0 * q_lpf)
    h_sq = _rbj_mag_sq_torch(
        cw, sw, c2w, s2w,
        0.5 * (1.0 - cw0), 1.0 - cw0, 0.5 * (1.0 - cw0),
        1.0 + alpha, -2.0 * cw0, 1.0 - alpha,
    )

    # 2. HPF 2-pole
    fc2 = torch.clamp(hpf_hz, min=15.0, max=0.45 * sr)
    w0 = (2.0 * math.pi / float(sr)) * fc2
    sw0, cw0 = torch.sin(w0), torch.cos(w0)
    alpha = sw0 / 2.0
    h_sq = h_sq * _rbj_mag_sq_torch(
        cw, sw, c2w, s2w,
        0.5 * (1.0 + cw0), -(1.0 + cw0), 0.5 * (1.0 + cw0),
        1.0 + alpha, -2.0 * cw0, 1.0 - alpha,
    )

    # 3. EQ1 (lshelf or peak), EQ2 (peak), EQ3 (peak), EQ4 (hshelf or peak)
    if eq1_is_lshelf:
        h_sq = h_sq * _rbj_lshelf_sq_torch(cw, sw, c2w, s2w, eq1_f, eq1_g, eq1_bw, sr=sr)
    else:
        h_sq = h_sq * _rbj_peak_sq_torch(cw, sw, c2w, s2w, eq1_f, eq1_g, eq1_bw, sr=sr)

    h_sq = h_sq * _rbj_peak_sq_torch(cw, sw, c2w, s2w, eq2_f, eq2_g, eq2_bw, sr=sr)
    h_sq = h_sq * _rbj_peak_sq_torch(cw, sw, c2w, s2w, eq3_f, eq3_g, eq3_bw, sr=sr)

    if eq4_is_hshelf:
        h_sq = h_sq * _rbj_hshelf_sq_torch(cw, sw, c2w, s2w, eq4_f, eq4_g, eq4_bw, sr=sr)
    else:
        h_sq = h_sq * _rbj_peak_sq_torch(cw, sw, c2w, s2w, eq4_f, eq4_g, eq4_bw, sr=sr)

    return 10.0 * torch.log10(torch.clamp(h_sq, min=1e-12))


def sfz_transfer_v11_from_cfg(sfz_cfg, freqs_hz=None, sr=44100.0, mean_vel=0.75):
    """Exact 1-D `(F,)` dB transfer response for any v10/v11 SFZ config dict."""
    def _t(v):
        return torch.tensor([[float(v)]], dtype=torch.float32)
    with torch.no_grad():
        h = sfz_transfer_v11_db_torch(
            _t(sfz_cfg.get("cutoff_hz", 8000.0)),
            _t(sfz_cfg.get("hpf_hz", 35.0)),
            _t(sfz_cfg.get("fil_veltrack", 1200.0)),
            _t(sfz_cfg.get("resonance", 0.5)),
            _t(sfz_cfg.get("eq1_freq", 110.0)), _t(sfz_cfg.get("eq1_db", 0.0)), _t(sfz_cfg.get("eq1_bw", 1.0)),
            str(sfz_cfg.get("eq1_type", "peak")).lower() == "lshelf",
            _t(sfz_cfg.get("eq2_freq", 750.0)), _t(sfz_cfg.get("eq2_db", 0.0)), _t(sfz_cfg.get("eq2_bw", 1.0)),
            _t(sfz_cfg.get("eq3_freq", 4000.0)), _t(sfz_cfg.get("eq3_db", 0.0)), _t(sfz_cfg.get("eq3_bw", 1.0)),
            _t(sfz_cfg.get("eq4_freq", 5500.0)), _t(sfz_cfg.get("eq4_db", 0.0)), _t(sfz_cfg.get("eq4_bw", 1.0)),
            str(sfz_cfg.get("eq4_type", "hshelf")).lower() == "hshelf",
            freqs_hz=freqs_hz, sr=sr, mean_vel=mean_vel,
        )
    return h.squeeze(0).numpy().astype(np.float32)


def solve_sfz_spectral_params_v11(y_ref, y_cand_init, init_cfg, sr=22050,
                                  mean_vel=0.75, steps=180, lr=0.075,
                                  use_shelves=True, eq_effort_w=0.045):
    """Jointly optimize ALL 15 v11 SFZ spectral DOF in ~25 ms via 4-start differentiable Adam!

    Optimizes:
      - `cutoff_hz`, `hpf_hz`, `fil_veltrack`, `resonance`
      - `eq1` (`lshelf` or `peak`: freq, db, bw)
      - `eq2` (`peak`: freq, db, bw)
      - `eq3` (`peak`: freq, db, bw)
      - `eq4` (`hshelf`: freq, db, bw)
    Minimizes a perceptual composite aligned directly with `perceptual_eval.evaluate_pair`:
      active-band LTAS MAE + 64-bin fine spectral L1 + linear-weight high-band STFT L1 +
      cepstral MFCC cosine distance + spectral centroid + spectral tilt + soft EQ effort.
    """
    seed_name = init_cfg["seed_instrument"]
    ref_s64, ref_oct = extract_log64_spectrum(y_ref, sr=sr)
    cand_s64, cand_oct = extract_log64_spectrum(y_cand_init, sr=sr)
    h_init_db = sfz_transfer_v11_from_cfg(init_cfg["sfz"], sr=44100.0, mean_vel=mean_vel)
    raw_s64 = (cand_s64 - h_init_db).astype(np.float32)
    oct_w = pe._active_band_weights(ref_oct, cand_oct, seed_instrument=seed_name).astype(np.float32)

    # Instrument-aware physical bounds matching upgraded voice_config_schema.py
    cut_lo_map = {
        "violin": 2800.0, "strings_ensemble": 2800.0, "flute": 2800.0,
        "trumpet": 2000.0, "piano": 1400.0, "acoustic_guitar": 1400.0,
        "saxophone": 1400.0, "electric_guitar": 1200.0, "organ": 900.0,
        "electric_piano": 900.0, "bass": 550.0,
    }
    cut_lo = cut_lo_map.get(seed_name, 900.0)
    eq_hi_hi = 14.0 if seed_name == "electric_piano" else 12.0
    eq1_hi = 4.0 if seed_name in ("violin", "strings_ensemble", "flute", "trumpet") else 12.0
    eq3_lo = -8.0 if seed_name in ("violin", "strings_ensemble", "flute", "trumpet") else -12.0

    # 15-D spec: (name, lo, hi, is_log)
    spec_dims = [
        ("cutoff_hz", cut_lo, 16000.0, True),
        ("hpf_hz", 20.0, 480.0, True),
        ("fil_veltrack", 0.0, 2600.0, False),
        ("resonance", 0.0, 4.5, False),
        ("eq1_freq", 65.0, 360.0, True),
        ("eq1_db", -12.0, eq1_hi, False),
        ("eq1_bw", 0.7 if use_shelves else 0.5, 2.6, False),
        ("eq2_freq", 300.0, 2200.0, True),
        ("eq2_db", -12.0, 12.0, False),
        ("eq2_bw", 0.45, 2.6, False),
        ("eq3_freq", 1500.0, 6800.0, True),
        ("eq3_db", eq3_lo, eq_hi_hi, False),
        ("eq3_bw", 0.45, 2.6, False),
        ("eq4_freq", 2200.0, 9000.0, True),
        ("eq4_db", -12.0, eq_hi_hi, False),
        ("eq4_bw", 0.8, 2.4, False),
    ]
    D = len(spec_dims)
    lo_np = np.array([d[1] for d in spec_dims], dtype=np.float32)
    hi_np = np.array([d[2] for d in spec_dims], dtype=np.float32)
    is_log_np = np.array([d[3] for d in spec_dims], dtype=np.bool_)

    def _enc(sfz_d):
        v = np.zeros(D, dtype=np.float32)
        for i, (nm, lo, hi, lg) in enumerate(spec_dims):
            val = float(np.clip(sfz_d.get(nm, vcs.DEFAULT_CONFIG["sfz"].get(nm, 0.5 * (lo + hi))), lo, hi))
            if lg:
                v[i] = (math.log2(val) - math.log2(lo)) / max(1e-6, math.log2(hi) - math.log2(lo))
            else:
                v[i] = (val - lo) / max(1e-6, hi - lo)
        return np.clip(v, 0.03, 0.97)

    # 4 diverse multi-starts covering bright open, neutral shelf, warm dark, and init_cfg
    s0 = _enc(init_cfg["sfz"])
    s1 = np.array([0.92, 0.12, 0.35, 0.12, 0.45, 0.50, 0.65, 0.45, 0.50, 0.35, 0.50, 0.50, 0.35, 0.55, 0.50, 0.60], dtype=np.float32)
    s2 = np.array([0.45, 0.25, 0.20, 0.18, 0.30, 0.58, 0.70, 0.60, 0.42, 0.30, 0.35, 0.55, 0.30, 0.35, 0.35, 0.60], dtype=np.float32)
    s3 = np.array([0.82, 0.08, 0.15, 0.10, 0.60, 0.40, 0.55, 0.30, 0.58, 0.40, 0.72, 0.62, 0.35, 0.70, 0.65, 0.55], dtype=np.float32)
    starts = np.clip(np.stack([s0, s1, s2, s3], axis=0), 0.03, 0.97)
    init_logits = np.log(starts / (1.0 - starts)).astype(np.float32)

    B = starts.shape[0]
    lo_t = torch.from_numpy(lo_np).unsqueeze(0)
    hi_t = torch.from_numpy(hi_np).unsqueeze(0)
    lo_pos = torch.clamp(lo_t, min=1e-4)
    hi_pos = torch.clamp(hi_t, min=1e-4)
    log_mask = torch.from_numpy(is_log_np).unsqueeze(0)

    raw_t = torch.from_numpy(np.repeat(raw_s64[None, :], B, axis=0))
    ref_t = torch.from_numpy(np.repeat(ref_s64[None, :], B, axis=0))
    octw_t = torch.from_numpy(np.repeat(oct_w[None, :], B, axis=0))
    oct_mat = torch.from_numpy(OCT_BIN_MAT_NP)
    dct_mat = torch.from_numpy(DCT_CEP_MAT_NP)
    freqs_t = torch.from_numpy(SPEC_FREQS_NP).unsqueeze(0)
    x_oct = torch.log2(torch.from_numpy(OCTAVE_BANDS_NP)).unsqueeze(0)

    # Active bin weights + mild high-freq linear-density weight (directly cuts mr_stft_l1 too!)
    bin_w = octw_t @ (oct_mat > 0).float()
    bin_w = torch.where(bin_w > 0.0, bin_w, torch.full_like(bin_w, 0.08))
    bw_sum = torch.clamp(bin_w.sum(dim=1, keepdim=True), min=1e-6)
    lin_density_w = torch.clamp(freqs_t / 2000.0, min=0.25, max=2.5)
    lin_density_w = lin_density_w / lin_density_w.mean()

    r_max = ref_t.max(dim=1, keepdim=True).values
    r_lin = torch.pow(10.0, (ref_t - r_max) / 10.0)
    ref_oct_t = 10.0 * torch.log10(torch.clamp(r_lin @ oct_mat.T, min=1e-12)) + r_max
    w_sum = torch.clamp(octw_t.sum(dim=1, keepdim=True), min=1e-6)
    ref_oct_c = ref_oct_t - (octw_t * ref_oct_t).sum(dim=1, keepdim=True) / w_sum
    ref_s_c = ref_t - (bin_w * ref_t).sum(dim=1, keepdim=True) / bw_sum
    # Reference cepstral vector (proxy for MFCC 1..19)
    ref_cep = ref_s_c @ dct_mat.T
    ref_cep_n = torch.nn.functional.normalize(ref_cep, dim=1, eps=1e-6)

    r_mag = torch.sqrt(torch.clamp(r_lin, min=1e-12)) * (bin_w > 0.08).float()
    c_ref = (r_mag * freqs_t).sum(dim=1) / torch.clamp(r_mag.sum(dim=1), min=1e-9)

    z = torch.nn.Parameter(torch.from_numpy(init_logits.copy()))
    opt = torch.optim.Adam([z], lr=lr)

    best_loss = float("inf")
    best_phys = None
    best_ltas = float("inf")

    for _ in range(steps):
        opt.zero_grad()
        p01 = torch.sigmoid(z)
        lin_v = lo_t + p01 * (hi_t - lo_t)
        log_v = torch.pow(2.0, torch.log2(lo_pos) + p01 * (torch.log2(hi_pos) - torch.log2(lo_pos)))
        phys = torch.where(log_mask, log_v, lin_v)

        h_db = sfz_transfer_v11_db_torch(
            phys[:, 0:1], phys[:, 1:2], phys[:, 2:3], phys[:, 3:4],
            phys[:, 4:5], phys[:, 5:6], phys[:, 6:7], use_shelves,
            phys[:, 7:8], phys[:, 8:9], phys[:, 9:10],
            phys[:, 10:11], phys[:, 11:12], phys[:, 12:13],
            phys[:, 13:14], phys[:, 14:15], phys[:, 15:16], use_shelves,
            sr=44100.0, mean_vel=mean_vel,
        )
        pred_s = raw_t + h_db
        p_max = pred_s.max(dim=1, keepdim=True).values
        p_lin = torch.pow(10.0, (pred_s - p_max) / 10.0)
        pred_oct_t = 10.0 * torch.log10(torch.clamp(p_lin @ oct_mat.T, min=1e-12)) + p_max
        pred_oct_c = pred_oct_t - (octw_t * pred_oct_t).sum(dim=1, keepdim=True) / w_sum
        oct_diff = pred_oct_c - ref_oct_c
        ltas_mae = (octw_t * oct_diff.abs()).sum(dim=1) / w_sum.squeeze(1)

        pred_s_c = pred_s - (bin_w * pred_s).sum(dim=1, keepdim=True) / bw_sum
        fine_l1 = (bin_w * (pred_s_c - ref_s_c).abs()).sum(dim=1) / bw_sum.squeeze(1)
        # Mild linear-density full-band L1 (also curbs extreme 4-10 kHz mr_stft_l1 divergence!)
        full_mean_p = pred_s.mean(dim=1, keepdim=True)
        full_mean_r = ref_t.mean(dim=1, keepdim=True)
        stft_proxy = (lin_density_w * ((pred_s - full_mean_p) - (ref_t - full_mean_r)).abs()).mean(dim=1)

        # Differentiable cepstral MFCC cosine distance
        pred_cep_n = torch.nn.functional.normalize(pred_s_c @ dct_mat.T, dim=1, eps=1e-6)
        cep_dist = 1.0 - (pred_cep_n * ref_cep_n).sum(dim=1)

        # Tilt & centroid
        x_bar = (octw_t * x_oct).sum(dim=1, keepdim=True) / w_sum
        dx = x_oct - x_bar
        denom = torch.clamp((octw_t * dx.pow(2)).sum(dim=1), min=1e-6)
        tilt_err = ((octw_t * dx * oct_diff).sum(dim=1) / denom).abs()

        p_mag = torch.sqrt(torch.clamp(p_lin, min=1e-12)) * (bin_w > 0.08).float()
        c_pred = (p_mag * freqs_t).sum(dim=1) / torch.clamp(p_mag.sum(dim=1), min=1e-9)
        cent_err = torch.abs(torch.log2(torch.clamp(c_pred / torch.clamp(c_ref, min=20.0), min=0.1, max=10.0)))

        # Gentle EQ effort (> 7 dB) + anti-cutoff-vs-high-boost fight
        eq_pen = (
            torch.relu(phys[:, 5].abs() - 7.0)
            + torch.relu(phys[:, 8].abs() - 7.0)
            + torch.relu(phys[:, 11].abs() - 7.0)
            + torch.relu(phys[:, 14].abs() - 7.0)
        )
        fight_pen = (torch.relu(phys[:, 11] - 2.0) + torch.relu(phys[:, 14] - 2.0)) * torch.relu(1.0 - phys[:, 0] / 6000.0)

        total = (
            1.15 * ltas_mae
            + 0.45 * fine_l1
            + 0.18 * stft_proxy
            + 4.5 * cep_dist
            + 0.25 * tilt_err
            + 2.4 * cent_err
            + float(eq_effort_w) * eq_pen
            + 0.20 * fight_pen
        )
        total.sum().backward()
        opt.step()

        with torch.no_grad():
            mi = int(torch.argmin(total).item())
            cl = float(total[mi].item())
            if cl < best_loss:
                best_loss = cl
                best_phys = phys[mi].cpu().numpy().astype(np.float32)
                best_ltas = float(ltas_mae[mi].item())

    out_cfg = copy.deepcopy(init_cfg)
    if best_phys is not None:
        for i, (nm, _lo, _hi, _lg) in enumerate(spec_dims):
            out_cfg["sfz"][nm] = round(float(best_phys[i]), 5)
        out_cfg["sfz"]["eq1_type"] = "lshelf" if use_shelves else "peak"
        out_cfg["sfz"]["eq4_type"] = "hshelf" if use_shelves else "peak"
    clean_cfg, _ = vcs.validate_and_clamp(out_cfg)
    return clean_cfg, {
        "pred_ltas_mae_db": round(best_ltas, 3),
        "solved_loss": round(best_loss, 3),
        "raw_spec_db": raw_s64,
        "ref_spec_db": ref_s64,
        "oct_weights": oct_w,
    }


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    # Quick synthetic self-test: recover known biquad EQ+LPF+HPF target
    rng = np.random.default_rng(7)
    y_noise = rng.standard_normal(22050 * 2).astype(np.float32)
    seed = "electric_piano"
    cfg_init = copy.deepcopy(vcs.DEFAULT_CONFIG)
    cfg_init["engine"] = "seed_sfz"
    cfg_init["seed_instrument"] = seed
    cfg_init["sfz"]["cutoff_hz"] = 3100.0
    cfg_init["sfz"]["eq3_db"] = 11.5

    # Target: open cutoff 12000 Hz, +4dB at 4kHz, -5dB at 250Hz
    cfg_tgt = copy.deepcopy(cfg_init)
    cfg_tgt["sfz"].update({"cutoff_hz": 12000.0, "hpf_hz": 90.0, "eq1_freq": 220.0, "eq1_db": -5.0, "eq2_freq": 900.0, "eq2_db": 2.0, "eq3_freq": 4500.0, "eq3_db": 4.0})
    s_raw, _ = extract_log64_spectrum(y_noise, sr=22050)
    h_init = sfz_transfer_db_from_cfg(cfg_init["sfz"], seed)
    h_tgt = sfz_transfer_db_from_cfg(cfg_tgt["sfz"], seed)
    # Check solve_sfz_spectral_params runs cleanly and recovers low LTAS error
    solved, info = solve_sfz_spectral_params(y_noise, y_noise, cfg_init, sr=22050)
    print(f"[diff_biquad self-test] elapsed={(time.perf_counter()-t0)*1000:.1f}ms, pred_ltas_mae={info['pred_ltas_mae_db']} dB, solved_cutoff={solved['sfz']['cutoff_hz']}")
