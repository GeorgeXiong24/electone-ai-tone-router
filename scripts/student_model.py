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


def allowed_seeds_for_stem(stem):
    """Return stem-constrained candidate seeds."""
    if stem == "bass":
        return ["bass"]
    if stem == "guitar":
        return ["acoustic_guitar"]
    if stem == "piano":
        return ["piano", "electric_piano"]
    return [s for s in SEED_VOCAB if s != "bass"]


def _effective_bounds(param_name, seed_name):
    lo, hi = vcs.PARAM_BOUNDS["sfz"][param_name]
    if param_name == "cutoff_hz":
        if seed_name in ("violin", "strings_ensemble", "flute"):
            lo = max(lo, 4500.0)
        elif seed_name == "electric_piano":
            lo = max(lo, 1400.0)
        elif seed_name in ("piano", "acoustic_guitar", "saxophone"):
            lo = max(lo, 3000.0)
        else:
            lo = max(lo, 1500.0)
    elif param_name in ("eq1_db", "eq2_db", "eq3_db"):
        lo = -9.0
        hi = 12.0 if (seed_name == "electric_piano" and param_name == "eq3_db") else 9.0
        if seed_name in ("violin", "strings_ensemble", "flute"):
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
KB_DIM = 3
LEGACY_IN_DIM = ACOUSTIC_DIM + KB_DIM          # 87
FUSED_IN_DIM = ACOUSTIC_DIM + CLAP_DIM + KB_DIM  # 599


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
                 hidden=384, use_clap=False, dropout=0.20):
        super().__init__()
        self.use_clap = bool(use_clap or in_dim == FUSED_IN_DIM)
        self.in_dim = FUSED_IN_DIM if self.use_clap else in_dim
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

    def forward(self, x):
        if self.use_clap:
            # Layout: [acoustic(84), clap(512), kb_oh(3)]
            x_ac_kb = torch.cat([x[:, :ACOUSTIC_DIM], x[:, ACOUSTIC_DIM + CLAP_DIM:]], dim=-1)
            x_clap = x[:, ACOUSTIC_DIM:ACOUSTIC_DIM + CLAP_DIM]
            h0 = torch.cat([self.acoustic_stem(x_ac_kb), self.clap_stem(x_clap)], dim=-1)
            h = self.norm(self.blocks(h0))
        else:
            h = self.norm(self.blocks(self.stem(x)))
        seed_logits = self.seed_head(h)
        seed_probs = torch.softmax(seed_logits, dim=-1)
        param_pred = torch.sigmoid(self.param_head(torch.cat([h, seed_probs], dim=-1)))
        return seed_logits, param_pred
