"""Music-native MERT-v1-95M multi-layer timbre encoder (deep_v10).

Loads `workspace/models/mert-v1-95m` strictly offline (24 kHz HuBERT/MERT architecture,
13 transformer hidden layers x 768-dim) and extracts L2-normalized per-layer mean
representations of shape `(13, 768)` float32 per 5-second audio window.

Keeping all 13 layers lets `VoiceConfigStudentV10` learn tiny 13-scalar softmax layer
attention weights separately for:
  - Instrument identity (middle/upper layers 4-10 excel at reed vs brass, solo vs ensemble,
    acoustic vs electric guitar, Rhodes vs piano, flute vs pipe organ)
  - Acoustic brightness & articulation (early layers 1-5 preserve spectral/transient detail)
"""
import os
import sys
import threading
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MERT_DIR = os.path.join(_cache_env.WORKSPACE, "models", "mert-v1-95m")
MERT_SR = 24000
MERT_LAYERS = 13
MERT_DIM = 768

_CACHE = {
    "model": None,
    "processor": None,
    "device": None,
    "failed": False,
}
_LOCK = threading.Lock()


def has_mert():
    return (
        os.path.isfile(os.path.join(MERT_DIR, "pytorch_model.bin"))
        or os.path.isfile(os.path.join(MERT_DIR, "model.safetensors"))
    )


def _get_mert():
    with _LOCK:
        if _CACHE["failed"]:
            return None, None, None
        if _CACHE["model"] is not None:
            return _CACHE["model"], _CACHE["processor"], _CACHE["device"]
        if not has_mert():
            _CACHE["failed"] = True
            return None, None, None
        try:
            from transformers import AutoModel, Wav2Vec2FeatureExtractor, HubertModel
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            try:
                processor = Wav2Vec2FeatureExtractor.from_pretrained(
                    MERT_DIR, trust_remote_code=True, local_files_only=True
                )
            except Exception:
                processor = Wav2Vec2FeatureExtractor(
                    feature_size=1, sampling_rate=MERT_SR, padding_value=0.0,
                    return_attention_mask=True, do_normalize=True,
                )
            try:
                # Native HubertModel loads MERT-v1-95M weights cleanly under transformers 5.x
                # with full output_hidden_states support and zero nnAudio dependency.
                model = HubertModel.from_pretrained(
                    MERT_DIR, local_files_only=True
                ).to(device)
            except Exception:
                model = AutoModel.from_pretrained(
                    MERT_DIR, trust_remote_code=True, local_files_only=True
                ).to(device)
            model.config.output_hidden_states = True
            model.eval()
            _CACHE["model"] = model
            _CACHE["processor"] = processor
            _CACHE["device"] = device
            return model, processor, device
        except Exception as e:
            print(f"[mert_encoder] Warning: could not load MERT-v1-95M: {e}", flush=True)
            _CACHE["failed"] = True
            return None, None, None


def _load_active_24k(wav_or_array, sr=MERT_SR, max_sec=5.0):
    import librosa
    if isinstance(wav_or_array, str):
        y, _ = librosa.load(wav_or_array, sr=MERT_SR, mono=True)
    else:
        y = np.asarray(wav_or_array, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != MERT_SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=MERT_SR)
    if len(y) == 0:
        return np.zeros(MERT_SR, dtype=np.float32)
    win = int(round(max_sec * MERT_SR))
    if len(y) > win:
        hop = max(1, int(0.5 * MERT_SR))
        best_i, best_e = 0, -1.0
        for i in range(0, len(y) - win + 1, hop):
            seg = y[i:i + win]
            e = float(np.mean(seg ** 2))
            if e > best_e:
                best_e = e
                best_i = i
        y = y[best_i:best_i + win]
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    return (y * (0.1 / rms)).astype(np.float32)


def layer_embeddings(wav_or_array, sr=MERT_SR, max_sec=5.0):
    """Return L2-normalized `(13, 768)` float32 MERT layer embeddings, or None if unavailable."""
    model, processor, device = _get_mert()
    if model is None:
        return None
    y = _load_active_24k(wav_or_array, sr=sr, max_sec=max_sec)
    with _LOCK:
        inputs = processor(y, sampling_rate=MERT_SR, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
            hs = torch.stack(out.hidden_states, dim=0).squeeze(1)  # [13, T, 768]
            pooled = hs.mean(dim=1)  # [13, 768]
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
    return pooled.detach().cpu().numpy().astype(np.float32)


def pooled_embedding(wav_or_array, sr=MERT_SR, layer_weights=None, max_sec=5.0):
    """Return a single L2-normalized `(768,)` float32 MERT timbre vector."""
    le = layer_embeddings(wav_or_array, sr=sr, max_sec=max_sec)
    if le is None:
        return None
    if layer_weights is None:
        # Default middle-upper music timbre weighting (layers 4..10 emphasized)
        w = np.array([0.02, 0.03, 0.04, 0.06, 0.10, 0.12, 0.13, 0.13, 0.12, 0.10, 0.07, 0.05, 0.03], dtype=np.float32)
    else:
        w = np.asarray(layer_weights, dtype=np.float32)
    w = w / (float(w.sum()) + 1e-8)
    v = (w[:, None] * le).sum(axis=0)
    v = v / (float(np.linalg.norm(v)) + 1e-8)
    return v.astype(np.float32)


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    test_wav = os.path.join(_cache_env.WORKSPACE, "stems", "韦礼安 - 女孩", "guitar.flac")
    le = layer_embeddings(test_wav)
    print(f"has_mert={has_mert()}, shape={None if le is None else le.shape}, elapsed={(time.perf_counter()-t0):.2f}s")
