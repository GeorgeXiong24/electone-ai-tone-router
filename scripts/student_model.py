"""Student Model (Phase 1.2): 84-dim audio features + 3-dim KB role -> seed_instrument + 8 SFZ params."""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import voice_config_schema as vcs  # noqa: E402

SEED_VOCAB = [
    "piano",
    "electric_piano",
    "acoustic_guitar",
    "bass",
    "violin",
    "strings_ensemble",
    "flute",
    "saxophone",
    "electric_guitar",
    "trumpet",
    "organ",
]
SEED_TO_IDX = {s: i for i, s in enumerate(SEED_VOCAB)}

KB_VOCAB = ["right", "left", "pedal"]
KB_TO_OH = {
    "right": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "pedal": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "右手": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "左手": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "脚": np.array([0.0, 0.0, 1.0], dtype=np.float32),
}

PARAM_NAMES = [
    "cutoff_hz",
    "hpf_hz",
    "fil_veltrack",
    "amp_veltrack",
    "ampeg_attack",
    "ampeg_release",
    "eq1_db",
    "eq2_db",
    "eq3_db",
    "eq1_freq",
    "eq2_freq",
    "eq3_freq",
]

_LOG_PARAMS = {"cutoff_hz", "hpf_hz", "eq1_freq", "eq2_freq", "eq3_freq"}


def allowed_seeds_for_stem(stem, seed_vocab=None):
    """Return stem-constrained candidate seeds."""
    vocab = list(seed_vocab) if seed_vocab is not None else list(SEED_VOCAB)
    vset = set(vocab)
    if stem == "bass":
        return [s for s in ("bass",) if s in vset]
    if stem == "guitar":
        return [s for s in ("acoustic_guitar", "electric_guitar") if s in vset]
    if stem == "piano":
        return [s for s in ("piano", "electric_piano", "organ") if s in vset]
    return [s for s in vocab if s != "bass"]


def resolve_stem_candidates(stem, raw_probs, seed_vocab=None,
                            override_prob=0.65, override_ratio=2.8):
    """Soft stem routing: enforce strict stem prior normally, but allow high-confidence
    out-of-stem rescue when BS-RoFormer dumps a sustained wind/brass/organ instrument
    (e.g. pipe organ or flute) into `guitar` or `piano` stems.

    Returns `(candidate_seeds, masked_probs, rescue_triggered, raw_top_seed)`.
    """
    vocab = list(seed_vocab) if seed_vocab is not None else list(SEED_VOCAB)
    probs = np.asarray(raw_probs, dtype=np.float64)
    if stem == "bass":
        allowed = allowed_seeds_for_stem("bass", vocab)
        mp = np.array([probs[i] if vocab[i] in allowed else 0.0 for i in range(len(vocab))], dtype=np.float64)
        mp = mp / mp.sum() if mp.sum() > 0 else np.array([1.0 if vocab[i] in allowed else 0.0 for i in range(len(vocab))])
        return allowed, mp, False, "bass"

    strict = allowed_seeds_for_stem(stem, vocab)
    nb_probs = np.array([probs[i] if vocab[i] != "bass" else 0.0 for i in range(len(vocab))], dtype=np.float64)
    if nb_probs.sum() > 0:
        nb_probs /= nb_probs.sum()
    raw_top_idx = int(np.argmax(nb_probs))
    raw_top_seed = vocab[raw_top_idx]
    raw_top_p = float(nb_probs[raw_top_idx])

    strict_set = set(strict)
    strict_max_p = max((float(nb_probs[i]) for i, s in enumerate(vocab) if s in strict_set), default=0.0)
    # Only rescue guitar/piano into clearly distinct wind/bowed/organ families (avoids guitar<->ep confusion)
    rescue_pool = {"organ", "flute", "violin", "strings_ensemble", "trumpet", "saxophone"}
    rescue = (
        stem in ("guitar", "piano")
        and raw_top_seed not in strict_set
        and raw_top_seed in rescue_pool
        and raw_top_p >= float(override_prob)
        and raw_top_p >= float(override_ratio) * max(strict_max_p, 1e-6)
    )
    if rescue:
        cand_seeds = [raw_top_seed] + [s for s in strict if s != raw_top_seed]
        cand_set = set(cand_seeds)
        mp = np.array([nb_probs[i] if vocab[i] in cand_set else 0.0 for i in range(len(vocab))], dtype=np.float64)
    else:
        cand_seeds = strict
        mp = np.array([nb_probs[i] if vocab[i] in strict_set else 0.0 for i in range(len(vocab))], dtype=np.float64)

    if mp.sum() > 0:
        mp /= mp.sum()
    else:
        for i, s in enumerate(vocab):
            if s in cand_seeds:
                mp[i] = 1.0 / max(1, len(cand_seeds))
    return cand_seeds, mp, rescue, raw_top_seed


def _effective_bounds(param_name, seed_name):
    lo, hi = vcs.PARAM_BOUNDS["sfz"][param_name]
    if param_name == "cutoff_hz":
        if seed_name in ("violin", "strings_ensemble", "flute"):
            lo = max(lo, 4500.0)
        elif seed_name == "trumpet":
            lo = max(lo, 3500.0)
        elif seed_name == "electric_piano":
            lo = max(lo, 1400.0)
        elif seed_name in ("piano", "acoustic_guitar", "saxophone"):
            lo = max(lo, 3000.0)
        elif seed_name in ("electric_guitar", "organ"):
            lo = max(lo, 2400.0)
        else:
            lo = max(lo, 1500.0)
    elif param_name in ("eq1_db", "eq2_db", "eq3_db"):
        lo = -9.0
        hi = 12.0 if (seed_name == "electric_piano" and param_name == "eq3_db") else 9.0
        if seed_name in ("violin", "strings_ensemble", "flute", "trumpet"):
            if param_name == "eq3_db":
                lo = -6.0
            elif param_name == "eq1_db":
                hi = 3.0
    return float(lo), float(hi)


def encode_params(sfz_cfg, seed_name):
    """Encode an SFZ config dict into normalized [0, 1]^11 targets (log-scale for cutoff/eq freqs)."""
    out = np.zeros(len(PARAM_NAMES), dtype=np.float32)
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = _effective_bounds(name, seed_name)
        raw_val = sfz_cfg.get(name, vcs.DEFAULT_CONFIG["sfz"][name])
        val = float(np.clip(raw_val, lo, hi))
        if name in _LOG_PARAMS:
            norm = (np.log2(val) - np.log2(lo)) / max(1e-6, (np.log2(hi) - np.log2(lo)))
        else:
            norm = (val - lo) / max(1e-6, (hi - lo))
        out[i] = float(np.clip(norm, 0.0, 1.0))
    return out


def default_param_vec(seed_name):
    """Return the normalized [0, 1]^12 parameter vector for a seed's neutral default SFZ config."""
    import json
    sfz_cfg = dict(vcs.DEFAULT_CONFIG["sfz"])
    if os.path.isfile(vcs.SEED_REGISTRY_PATH):
        try:
            reg = json.load(open(vcs.SEED_REGISTRY_PATH, encoding="utf-8"))
            info = reg.get(seed_name)
            if info:
                sfz_cfg["cutoff_hz"] = float(info.get("default_cutoff_hz", sfz_cfg["cutoff_hz"]))
                sfz_cfg["ampeg_attack"] = float(info.get("default_attack", sfz_cfg["ampeg_attack"]))
                sfz_cfg["ampeg_release"] = float(info.get("default_release", sfz_cfg["ampeg_release"]))
        except Exception:
            pass
    return encode_params(sfz_cfg, seed_name)


def decode_params(vec_01, seed_name):
    """Decode normalized [0, 1]^11 prediction into a validated VoiceConfig dict."""
    sfz_cfg = dict(vcs.DEFAULT_CONFIG["sfz"])
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = _effective_bounds(name, seed_name)
        p = float(np.clip(vec_01[i], 0.0, 1.0))
        if name in _LOG_PARAMS:
            val = 2.0 ** (np.log2(lo) + p * (np.log2(hi) - np.log2(lo)))
        else:
            val = lo + p * (hi - lo)
        sfz_cfg[name] = round(float(val), 5)
    sfz_cfg["lfo_vibrato_cents"] = 0.0
    cfg = {
        "engine": "seed_sfz",
        "seed_instrument": seed_name,
        "cleaning": dict(vcs.DEFAULT_CONFIG["cleaning"]),
        "sampling": dict(vcs.DEFAULT_CONFIG["sampling"]),
        "sfz": sfz_cfg,
    }
    clean_cfg, _ = vcs.validate_and_clamp(cfg)
    return clean_cfg


ACOUSTIC_DIM = 84
CLAP_DIM = 512
MERT_LAYERS = 13
MERT_DIM = 768
MERT_FLAT_DIM = MERT_LAYERS * MERT_DIM            # 9984
KB_DIM = 3
LEGACY_IN_DIM = ACOUSTIC_DIM + KB_DIM             # 87
FUSED_IN_DIM = ACOUSTIC_DIM + CLAP_DIM + KB_DIM   # 599
V10_IN_DIM = ACOUSTIC_DIM + 2 * CLAP_DIM + MERT_FLAT_DIM + KB_DIM  # 11095
MIDI_MED_AC_IDX = 73                              # index of midi_med in audio_features 84-d vector


class _ResBlock(nn.Module):
    def __init__(self, dim=256, dropout=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class VoiceConfigStudent(nn.Module):
    """Compact MLP predicting seed_instrument logits + seed-conditioned normalized SFZ parameters.

    Supports both legacy 87-dim (84 acoustic + 3 kb_role) and v7 599-dim dual-branch
    (84 acoustic + 512 CLAP audio embedding + 3 kb_role) inputs.
    """

    def __init__(self, in_dim=87, n_seeds=len(SEED_VOCAB), n_params=len(PARAM_NAMES),
                 hidden=384, use_clap=False, dropout=0.20,
                 residual_params=False, seed_vocab=None):
        super().__init__()
        self.use_clap = bool(use_clap or in_dim == FUSED_IN_DIM)
        self.in_dim = FUSED_IN_DIM if self.use_clap else in_dim
        self.residual_params = bool(residual_params)
        self.n_seeds = int(n_seeds)
        if self.use_clap:
            half = hidden // 2
            self.acoustic_stem = nn.Sequential(
                nn.LayerNorm(ACOUSTIC_DIM + KB_DIM),
                nn.Linear(ACOUSTIC_DIM + KB_DIM, half),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.clap_stem = nn.Sequential(
                nn.LayerNorm(CLAP_DIM),
                nn.Linear(CLAP_DIM, half),
                nn.GELU(),
                nn.Dropout(min(0.35, dropout + 0.05)),
            )
            self.blocks = nn.Sequential(
                _ResBlock(hidden, dropout=dropout),
                _ResBlock(hidden, dropout=dropout),
            )
        else:
            self.stem = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(
                _ResBlock(hidden, dropout=0.15),
                _ResBlock(hidden, dropout=0.15),
                _ResBlock(hidden, dropout=0.15),
            )
        self.norm = nn.LayerNorm(hidden)
        self.seed_head = nn.Linear(hidden, n_seeds)
        self.param_head = nn.Linear(hidden + n_seeds, n_params)
        if self.residual_params:
            vocab = list(seed_vocab) if seed_vocab is not None else list(SEED_VOCAB)[:n_seeds]
            base_mat = np.stack([default_param_vec(s) for s in vocab], axis=0).astype(np.float32)
            base_clip = np.clip(base_mat, 0.03, 0.97)
            base_logits = np.log(base_clip / (1.0 - base_clip)).astype(np.float32)
            self.register_buffer("seed_default_logits", torch.from_numpy(base_logits))
            nn.init.normal_(self.param_head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.param_head.bias)

    def forward(self, x, seed_idx=None):
        if self.use_clap:
            # Layout: [acoustic(84), clap(512), kb_oh(3)]
            x_ac_kb = torch.cat([x[:, :ACOUSTIC_DIM], x[:, ACOUSTIC_DIM + CLAP_DIM:]], dim=-1)
            x_clap = x[:, ACOUSTIC_DIM:ACOUSTIC_DIM + CLAP_DIM]
            h0 = torch.cat([self.acoustic_stem(x_ac_kb), self.clap_stem(x_clap)], dim=-1)
            h = self.norm(self.blocks(h0))
        else:
            h = self.norm(self.blocks(self.stem(x)))
        seed_logits = self.seed_head(h)
        if seed_idx is not None:
            seed_cond = torch.nn.functional.one_hot(seed_idx.long(), num_classes=self.n_seeds).float()
        else:
            seed_cond = torch.softmax(seed_logits, dim=-1)
        delta_raw = self.param_head(torch.cat([h, seed_cond], dim=-1))
        if self.residual_params:
            base_logit = seed_cond @ self.seed_default_logits
            param_pred = torch.sigmoid(base_logit + delta_raw)
        else:
            param_pred = torch.sigmoid(delta_raw)
        return seed_logits, param_pred


class VoiceConfigStudentV9(nn.Module):
    """Decoupled deep_v9 Audio-Native Voice-Config Student.

    Keeps the exact 599-dim input layout `[acoustic_norm(84), clap(512), kb_oh(3)]`
    and solves deep_v8's two empirical failure modes discovered in 5-fold CV:
      1. SeedClassifier branch:
         - Removes `kb_role` shortcut and synthetic 1-library domain overfitting.
         - Anchors logits on tri-prototype CLAP cosine similarity (fold-train real
           audio centroids + frozen multi-prompt CLAP text prototypes + neutral SFZ
           audio prototypes), plus a compact low-rank acoustic+CLAP residual adapter.
      2. ParamRegressor branch (100% gradient-decoupled via `seed_logits.detach()`):
         - Computes explicit `ac_delta = x_ac - seed_neutral_ac_norm[seed]`.
         - Combines Empirical-Bayes shrunk per-seed logit priors (`seed_prior_logits`),
           a convex Ridge-initialized skip-linear layer on `ac_delta`, and a small
           nonlinear preference-refined residual MLP.
    """

    def __init__(self, n_seeds=len(SEED_VOCAB), n_params=len(PARAM_NAMES),
                 hidden=64, dropout=0.35, seed_vocab=None,
                 clap_text_protos=None, seed_real_clap=None,
                 seed_neutral_clap=None, seed_neutral_ac_norm=None,
                 seed_prior_logits=None):
        super().__init__()
        self.use_clap = True
        self.in_dim = FUSED_IN_DIM
        self.residual_params = True
        self.n_seeds = int(n_seeds)
        self.n_params = int(n_params)
        self.hidden = int(hidden)
        self.dropout = float(dropout)

        vocab = list(seed_vocab) if seed_vocab is not None else list(SEED_VOCAB)[:n_seeds]

        def _buf(arr, shape):
            if arr is None:
                return torch.zeros(shape, dtype=torch.float32)
            return torch.from_numpy(np.asarray(arr, dtype=np.float32))

        self.register_buffer("clap_text_protos", _buf(clap_text_protos, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_real_clap", _buf(seed_real_clap, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_neutral_clap", _buf(seed_neutral_clap, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_neutral_ac_norm", _buf(seed_neutral_ac_norm, (n_seeds, ACOUSTIC_DIM)))

        if seed_prior_logits is None:
            base_mat = np.stack([default_param_vec(s) for s in vocab], axis=0).astype(np.float32)
            base_clip = np.clip(base_mat, 0.03, 0.97)
            base_logits = np.log(base_clip / (1.0 - base_clip)).astype(np.float32)
            self.register_buffer("seed_prior_logits", torch.from_numpy(base_logits))
        else:
            self.register_buffer("seed_prior_logits", _buf(seed_prior_logits, (n_seeds, n_params)))

        # --- Branch 1: Prototype-Anchored Seed Classifier (NO kb_role) ---
        # Initialized at calibrated 5-fold optimal blend: 18 * (0.60*real + 0.35*text + 0.05*aud)
        self.tau_real = nn.Parameter(torch.tensor(10.8, dtype=torch.float32))
        self.tau_text = nn.Parameter(torch.tensor(6.3, dtype=torch.float32))
        self.tau_aud = nn.Parameter(torch.tensor(0.9, dtype=torch.float32))
        self.anchor_bias = nn.Parameter(torch.zeros(n_seeds, dtype=torch.float32))

        # Low-rank strongly-regularized real-domain residual adapter
        self.seed_ac_linear = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(ACOUSTIC_DIM, n_seeds),
        )
        nn.init.zeros_(self.seed_ac_linear[1].weight)
        nn.init.zeros_(self.seed_ac_linear[1].bias)

        adapter_dim = max(24, hidden // 2)
        self.seed_clap_adapter = nn.Sequential(
            nn.Dropout(min(0.50, dropout + 0.10)),
            nn.Linear(CLAP_DIM, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim, n_seeds),
        )
        nn.init.normal_(self.seed_clap_adapter[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.seed_clap_adapter[-1].bias)

        # --- Branch 2: Gradient-Decoupled Seed-Relative Parameter Regressor ---
        self.seed_param_bias = nn.Parameter(torch.zeros(n_seeds, n_params, dtype=torch.float32))
        # Direct skip-linear path on ac_delta (warm-started from Ridge regression)
        self.param_linear = nn.Linear(ACOUSTIC_DIM, n_params)
        nn.init.zeros_(self.param_linear.weight)
        nn.init.zeros_(self.param_linear.bias)

        # Compact nonlinear residual MLP for seed/kb/preference interactions
        mlp_in = ACOUSTIC_DIM + n_seeds + KB_DIM
        self.param_mlp = nn.Sequential(
            nn.LayerNorm(mlp_in),
            nn.Dropout(dropout),
            nn.Linear(mlp_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_params),
        )
        nn.init.normal_(self.param_mlp[-1].weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.param_mlp[-1].bias)

    def forward(self, x, seed_idx=None):
        x_ac = x[:, :ACOUSTIC_DIM]
        x_clap_raw = x[:, ACOUSTIC_DIM:ACOUSTIC_DIM + CLAP_DIM]
        x_kb = x[:, ACOUSTIC_DIM + CLAP_DIM:]
        x_clap = torch.nn.functional.normalize(x_clap_raw, dim=-1, eps=1e-6)

        # 1. Prototype-anchored seed classification
        sim_real = x_clap @ self.seed_real_clap.t()
        sim_text = x_clap @ self.clap_text_protos.t()
        sim_aud = x_clap @ self.seed_neutral_clap.t()
        tr = torch.clamp(self.tau_real, 0.0, 30.0)
        tt = torch.clamp(self.tau_text, 0.0, 30.0)
        ta = torch.clamp(self.tau_aud, 0.0, 15.0)
        proto_logits = tr * sim_real + tt * sim_text + ta * sim_aud + self.anchor_bias
        seed_logits = proto_logits + self.seed_ac_linear(x_ac) + self.seed_clap_adapter(x_clap)

        # 2. Gradient-decoupled seed-relative parameter regression
        if seed_idx is not None:
            seed_cond = torch.nn.functional.one_hot(seed_idx.long(), num_classes=self.n_seeds).float()
        else:
            seed_cond = torch.softmax(seed_logits.detach(), dim=-1)

        neutral_ac = seed_cond @ self.seed_neutral_ac_norm
        ac_delta = x_ac - neutral_ac

        base_logit = seed_cond @ (self.seed_prior_logits + self.seed_param_bias)
        lin_delta = self.param_linear(ac_delta)
        mlp_delta = self.param_mlp(torch.cat([ac_delta, seed_cond, x_kb], dim=-1))
        param_pred = torch.sigmoid(base_logit + lin_delta + mlp_delta)
        return seed_logits, param_pred


class VoiceConfigStudentV10(nn.Module):
    """Tri-Backbone (CLAP-Music + CLAP-Unfused + MERT-v1-95M) Physics-Informed Student (deep_v10).

    Input layout (11,095-dim, single-tensor ONNX exportable):
        `[acoustic_norm(84), clap_music(512), clap_unfused(512), mert_13x768_flat(9984), kb_oh(3)]`

    Key breakthroughs validated via 5-fold ablations:
      1. Learnable 13-layer centered MERT attention (removes HuBERT/MERT anisotropy via
         fold-train `mert_layer_mean` before L2-norm) producing separate layer mixes for
         instrument timbre (`m_seed`) vs acoustic brightness/articulation (`m_param`).
      2. Branch 1 (SeedClassifier, zero kb_role shortcut):
         - Dual-CLAP 6-prototype semantic cosine anchor (CLAP-Music real/text/neutral +
           CLAP-Unfused real/text/neutral; avoids noisy unsupervised MERT centroids).
         - L2-SP anchored LogisticRegression-warmstarted linear probe on norm-balanced
           `[1.2*clap_music, 1.2*clap_unfused, 0.8*m_seed, 0.5*ac_unit]` + compact
           tri-backbone cross-modal residual adapter.
      3. Branch 2 (ParamRegressor, 100% gradient-decoupled via `seed_logits.detach()`):
         - Pitch-register-conditioned neutral SFZ acoustic baseline (`seed_neutral_ac_reg`,
           3 register bins interpolated smoothly at `x_ac[:, 73]` = `midi_med`).
         - Early-layer MERT timbre delta projection (`m_param - neutral_mert_param`).
         - Trained end-to-end with closed-loop differentiable SFZ biquad spectral loss
           (`diff_biquad.py`) + canonical envelope regression + preference ranking.
    """

    def __init__(self, n_seeds=len(SEED_VOCAB), n_params=len(PARAM_NAMES),
                 hidden=64, dropout=0.35, seed_vocab=None,
                 clap_text_protos=None, seed_real_clap=None, seed_neutral_clap=None,
                 clap_u_text_protos=None, seed_real_clap_u=None, seed_neutral_clap_u=None,
                 mert_layer_mean=None,
                 seed_neutral_ac_reg=None, seed_reg_centers=None,
                 seed_prior_logits=None):
        super().__init__()
        self.use_clap = True
        self.use_dual_clap = True
        self.use_mert = True
        self.residual_params = True
        self.in_dim = V10_IN_DIM
        self.n_seeds = int(n_seeds)
        self.n_params = int(n_params)
        self.hidden = int(hidden)
        self.dropout = float(dropout)

        vocab = list(seed_vocab) if seed_vocab is not None else list(SEED_VOCAB)[:n_seeds]

        def _buf(arr, shape, fill=0.0):
            if arr is None:
                return torch.full(shape, fill, dtype=torch.float32)
            return torch.from_numpy(np.asarray(arr, dtype=np.float32))

        self.register_buffer("clap_text_protos", _buf(clap_text_protos, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_real_clap", _buf(seed_real_clap, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_neutral_clap", _buf(seed_neutral_clap, (n_seeds, CLAP_DIM)))
        self.register_buffer("clap_u_text_protos", _buf(clap_u_text_protos, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_real_clap_u", _buf(seed_real_clap_u, (n_seeds, CLAP_DIM)))
        self.register_buffer("seed_neutral_clap_u", _buf(seed_neutral_clap_u, (n_seeds, CLAP_DIM)))
        self.register_buffer("mert_layer_mean", _buf(mert_layer_mean, (MERT_LAYERS, MERT_DIM)))
        self.register_buffer("seed_neutral_ac_reg", _buf(seed_neutral_ac_reg, (n_seeds, 3, ACOUSTIC_DIM)))
        self.register_buffer("seed_reg_centers", _buf(seed_reg_centers, (n_seeds, 3)))

        if seed_prior_logits is None:
            base_mat = np.stack([default_param_vec(s) for s in vocab], axis=0).astype(np.float32)
            base_clip = np.clip(base_mat, 0.03, 0.97)
            base_logits = np.log(base_clip / (1.0 - base_clip)).astype(np.float32)
            self.register_buffer("seed_prior_logits", torch.from_numpy(base_logits))
        else:
            self.register_buffer("seed_prior_logits", _buf(seed_prior_logits, (n_seeds, n_params)))

        # --- Branch 1: Dual-CLAP 6-Prototype Anchor + Per-Modality Low-Rank Adapters ---
        self.mert_seed_layer_logits = nn.Parameter(torch.tensor(
            [-0.4, -0.2, 0.1, 0.9, 1.1, 1.2, 1.3, 1.3, 1.1, 0.9, 0.2, -0.1, -0.3], dtype=torch.float32
        ))
        self.tau_cm_real = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.tau_cm_text = nn.Parameter(torch.tensor(3.4, dtype=torch.float32))
        self.tau_cm_aud = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.tau_cu_real = nn.Parameter(torch.tensor(5.0, dtype=torch.float32))
        self.tau_cu_text = nn.Parameter(torch.tensor(2.8, dtype=torch.float32))
        self.tau_cu_aud = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
        self.anchor_bias = nn.Parameter(torch.zeros(n_seeds, dtype=torch.float32))

        probe_dim = 2 * CLAP_DIM + MERT_DIM + ACOUSTIC_DIM
        self.seed_probe_drop = nn.Dropout(min(0.45, dropout + 0.05))
        self.seed_probe = nn.Linear(probe_dim, n_seeds)
        nn.init.zeros_(self.seed_probe.weight)
        nn.init.zeros_(self.seed_probe.bias)

        self.seed_ac_linear = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(ACOUSTIC_DIM, n_seeds),
        )
        nn.init.zeros_(self.seed_ac_linear[1].weight)
        nn.init.zeros_(self.seed_ac_linear[1].bias)

        def _low_rank(in_d, r_d):
            blk = nn.Sequential(
                nn.Dropout(min(0.50, dropout + 0.10)),
                nn.Linear(in_d, r_d),
                nn.LayerNorm(r_d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(r_d, n_seeds),
            )
            nn.init.normal_(blk[-1].weight, mean=0.0, std=0.008)
            nn.init.zeros_(blk[-1].bias)
            return blk

        self.seed_cm_adapter = _low_rank(CLAP_DIM, 24)
        self.seed_cu_adapter = _low_rank(CLAP_DIM, 24)
        self.seed_mert_adapter = _low_rank(MERT_DIM, 16)

        # --- Branch 2: Lean Register-Relative Physics-Informed Parameter Regressor ---
        self.seed_param_bias = nn.Parameter(torch.zeros(n_seeds, n_params, dtype=torch.float32))
        self.param_linear = nn.Linear(ACOUSTIC_DIM, n_params)
        nn.init.zeros_(self.param_linear.weight)
        nn.init.zeros_(self.param_linear.bias)

        mlp_in = ACOUSTIC_DIM + n_seeds + KB_DIM
        self.param_mlp = nn.Sequential(
            nn.LayerNorm(mlp_in),
            nn.Dropout(dropout),
            nn.Linear(mlp_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_params),
        )
        nn.init.normal_(self.param_mlp[-1].weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.param_mlp[-1].bias)

    def _pool_mert(self, x_mert_layers, layer_logits):
        centered = torch.nn.functional.normalize(
            x_mert_layers - self.mert_layer_mean.unsqueeze(0), dim=-1, eps=1e-6
        )
        w = torch.softmax(layer_logits, dim=0).view(1, MERT_LAYERS, 1)
        pooled = (w * centered).sum(dim=1)
        return torch.nn.functional.normalize(pooled, dim=-1, eps=1e-6)

    def forward(self, x, seed_idx=None):
        B = x.shape[0]
        c0 = ACOUSTIC_DIM
        c1 = c0 + CLAP_DIM
        c2 = c1 + CLAP_DIM
        m1 = c2 + MERT_FLAT_DIM

        x_ac = x[:, :c0]
        x_cm = torch.nn.functional.normalize(x[:, c0:c1], dim=-1, eps=1e-6)
        x_cu = torch.nn.functional.normalize(x[:, c1:c2], dim=-1, eps=1e-6)
        x_mert_layers = x[:, c2:m1].view(B, MERT_LAYERS, MERT_DIM)
        x_kb = x[:, m1:]

        m_seed = self._pool_mert(x_mert_layers, self.mert_seed_layer_logits)

        # 1. Dual-CLAP 6-prototype semantic anchor + calibrated Tri-Backbone probe & low-rank adapters
        proto_logits = (
            torch.clamp(self.tau_cm_real, 0.0, 25.0) * (x_cm @ self.seed_real_clap.t())
            + torch.clamp(self.tau_cm_text, 0.0, 25.0) * (x_cm @ self.clap_text_protos.t())
            + torch.clamp(self.tau_cm_aud, 0.0, 10.0) * (x_cm @ self.seed_neutral_clap.t())
            + torch.clamp(self.tau_cu_real, 0.0, 25.0) * (x_cu @ self.seed_real_clap_u.t())
            + torch.clamp(self.tau_cu_text, 0.0, 25.0) * (x_cu @ self.clap_u_text_protos.t())
            + torch.clamp(self.tau_cu_aud, 0.0, 10.0) * (x_cu @ self.seed_neutral_clap_u.t())
            + self.anchor_bias
        )
        x_ac_unit = 0.5 * torch.nn.functional.normalize(x_ac, dim=-1, eps=1e-6)
        probe_in = self.seed_probe_drop(torch.cat([1.2 * x_cm, 1.2 * x_cu, 0.8 * m_seed, x_ac_unit], dim=-1))
        seed_logits = (
            proto_logits
            + self.seed_probe(probe_in)
            + self.seed_ac_linear(x_ac)
            + self.seed_cm_adapter(x_cm)
            + self.seed_cu_adapter(x_cu)
            + self.seed_mert_adapter(m_seed)
        )

        # 2. Gradient-decoupled lean register-relative parameter regression
        if seed_idx is not None:
            seed_cond = torch.nn.functional.one_hot(seed_idx.long(), num_classes=self.n_seeds).float()
        else:
            seed_cond = torch.softmax(seed_logits.detach(), dim=-1)

        reg_centers = seed_cond @ self.seed_reg_centers  # [B, 3]
        midi_val = x_ac[:, MIDI_MED_AC_IDX:MIDI_MED_AC_IDX + 1]  # [B, 1]
        reg_w = torch.softmax(-((midi_val - reg_centers) / 0.90).pow(2), dim=-1)  # [B, 3]
        seed_reg_ac = torch.einsum("bs,srd->brd", seed_cond, self.seed_neutral_ac_reg)  # [B, 3, 84]
        neutral_ac = torch.einsum("br,brd->bd", reg_w, seed_reg_ac)  # [B, 84]
        ac_delta = x_ac - neutral_ac

        base_logit = seed_cond @ (self.seed_prior_logits + self.seed_param_bias)
        lin_delta = self.param_linear(ac_delta)
        mlp_delta = self.param_mlp(torch.cat([ac_delta, seed_cond, x_kb], dim=-1))
        param_pred = torch.sigmoid(base_logit + lin_delta + mlp_delta)
        return seed_logits, param_pred


def build_student_from_ckpt(ckpt, device="cpu"):
    """Instantiate legacy, v7/v8, v9_decoupled, or v10_mert_biquad Student model."""
    seed_vocab = ckpt["seed_vocab"]
    param_names = ckpt.get("param_names", PARAM_NAMES)
    arch = ckpt.get("arch", "v8")
    if arch in ("v10_mert_biquad", "v11_mert_biquad"):
        model = VoiceConfigStudentV10(
            n_seeds=len(seed_vocab),
            n_params=len(param_names),
            hidden=int(ckpt.get("hidden", 64)),
            dropout=float(ckpt.get("dropout", 0.35)),
            seed_vocab=seed_vocab,
        ).to(device)
    elif arch == "v9_decoupled":
        model = VoiceConfigStudentV9(
            n_seeds=len(seed_vocab),
            n_params=len(param_names),
            hidden=int(ckpt.get("hidden", 64)),
            dropout=float(ckpt.get("dropout", 0.35)),
            seed_vocab=seed_vocab,
        ).to(device)
    else:
        use_clap = bool(ckpt.get("use_clap", False))
        in_dim = int(ckpt.get("in_dim", FUSED_IN_DIM if use_clap else LEGACY_IN_DIM))
        dropout = float(ckpt.get("dropout", 0.25 if use_clap else 0.15))
        residual_params = bool(ckpt.get("residual_params", False))
        model = VoiceConfigStudent(
            in_dim=in_dim,
            n_seeds=len(seed_vocab),
            n_params=len(param_names),
            hidden=int(ckpt.get("hidden", 384)),
            use_clap=use_clap,
            dropout=dropout,
            residual_params=residual_params,
            seed_vocab=seed_vocab,
        ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model
