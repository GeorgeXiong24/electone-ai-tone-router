"""Audio-native CLAP perceptual similarity and zero-shot seed scorer (Phase 1.3 deep_v5).

Uses `laion/clap-htsat-unfused` cached under `workspace/cache/huggingface/` via `_cache_env`.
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

CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLAP_MUSIC_ID = "laion/larger_clap_music_and_speech"


def _resolve_local_clap_dir(variant="unfused"):
    if variant == "music":
        local_dir = os.path.join(_cache_env.WORKSPACE, "models", "clap-music-speech")
        if os.path.isfile(os.path.join(local_dir, "pytorch_model.bin")) or os.path.isfile(os.path.join(local_dir, "model.safetensors")):
            return local_dir
        snaps = os.path.join(_cache_env.CACHE_ROOT, "huggingface", "hub", "models--laion--larger_clap_music_and_speech", "snapshots")
        if os.path.isdir(snaps):
            for name in sorted(os.listdir(snaps)):
                cand = os.path.join(snaps, name)
                if os.path.isfile(os.path.join(cand, "pytorch_model.bin")):
                    return cand
        # Fallback to unfused if music checkpoint not yet downloaded
    snaps = os.path.join(_cache_env.CACHE_ROOT, "huggingface", "hub", "models--laion--clap-htsat-unfused", "snapshots")
    if os.path.isdir(snaps):
        for name in sorted(os.listdir(snaps)):
            cand = os.path.join(snaps, name)
            if os.path.isfile(os.path.join(cand, "pytorch_model.bin")):
                return cand
    return CLAP_MODEL_ID


def has_clap_music():
    local_dir = os.path.join(_cache_env.WORKSPACE, "models", "clap-music-speech")
    return os.path.isfile(os.path.join(local_dir, "pytorch_model.bin")) or os.path.isfile(os.path.join(local_dir, "model.safetensors"))

_SEED_PROMPTS = {
    "piano": "solo acoustic grand piano playing chords and melody",
    "electric_piano": "vintage rhodes electric piano playing warm chords",
    "acoustic_guitar": "solo acoustic steel-string or nylon guitar plucked strings",
    "electric_guitar": "clean electric guitar playing chords and melodic notes",
    "bass": "solo electric bass guitar low-end groove",
    "violin": "solo violin bowed string instrument playing melody",
    "strings_ensemble": "orchestral string ensemble violins and cellos playing sustained harmonies",
    "flute": "solo concert flute woodwind instrument playing melody",
    "saxophone": "solo tenor saxophone jazz woodwind instrument",
    "trumpet": "solo jazz or classical brass trumpet playing melody",
    "organ": "pipe organ or church organ playing sustained chords and melodies",
}

_SEED_PROMPT_ENSEMBLE = {
    "piano": [
        "solo acoustic grand piano playing chords and melody",
        "acoustic concert piano classical or jazz performance",
        "upright acoustic piano playing warm harmonic accompaniment",
        "percussive hammered acoustic piano keys with natural sustain",
    ],
    "electric_piano": [
        "vintage fender rhodes electric piano playing warm bell-like chords",
        "wurlitzer or rhodes tine electric piano soul jazz keyboard",
        "smooth warm electric piano chords with gentle tremolo",
        "electric keyboard rhodes ballad accompaniment",
    ],
    "acoustic_guitar": [
        "solo acoustic steel-string guitar fingerstyle plucked strings",
        "classical nylon-string acoustic guitar arpeggios and chords",
        "strummed acoustic guitar rhythm accompaniment",
        "warm woody acoustic guitar melody and chords",
    ],
    "electric_guitar": [
        "clean electric guitar playing melodic notes and chords",
        "jazz hollow-body clean electric guitar picking",
        "rock electric guitar riffs and sustained chords through amplifier",
        "bright electric guitar strumming and lead melody",
    ],
    "bass": [
        "solo electric bass guitar low-end groove",
        "upright double bass walking jazz bassline",
        "deep punchy bass guitar rhythm foundation",
        "low-register bass instrument playing root notes",
    ],
    "violin": [
        "solo violin bowed string instrument playing expressive melody",
        "classical solo violin with vibrato and bow articulation",
        "high-register solo fiddle or violin melodic line",
        "intimate solo violin performance",
    ],
    "strings_ensemble": [
        "orchestral string ensemble violins violas and cellos playing harmonies",
        "string quartet chamber ensemble sustained bowed strings",
        "lush orchestral string section legato accompaniment",
        "cinematic ensemble strings and cello harmony",
    ],
    "flute": [
        "solo concert flute woodwind instrument playing airy melody",
        "classical silver flute breathy pure melodic tone",
        "solo flute or pan flute woodwind performance",
        "high-register woodwind flute legato melody with vibrato",
    ],
    "saxophone": [
        "solo tenor saxophone jazz woodwind instrument",
        "expressive alto saxophone reed melody with warm vibrato",
        "smooth jazz saxophone ballad solo",
        "breathy brassy saxophone jazz improvisation",
    ],
    "trumpet": [
        "solo jazz or classical brass trumpet playing melody",
        "bright brass trumpet horn fanfare and solo",
        "warm jazz trumpet or flugelhorn melodic solo",
        "resonant brass trumpet sustained notes",
    ],
    "organ": [
        "pipe organ or church organ playing sustained chords and melodies",
        "cathedral pipe organ rich harmonic stops",
        "hammond electric organ sustained gospel jazz chords",
        "classical organ keyboard continuous sustained pipes",
    ],
}

_CACHES = {}
_LOCK = threading.Lock()


def _cache_for(variant="unfused"):
    v = "music" if (variant == "music" and has_clap_music()) else "unfused"
    if v not in _CACHES:
        _CACHES[v] = {
            "model": None,
            "processor": None,
            "device": None,
            "failed": False,
            "text_embeds": {},
            "ensemble_embeds": {},
            "model_src": None,
        }
    return v, _CACHES[v]


def _get_clap(variant="unfused"):
    with _LOCK:
        v, cache = _cache_for(variant)
        if cache["failed"]:
            return None, None, None
        if cache["model"] is not None:
            return cache["model"], cache["processor"], cache["device"]
        try:
            from transformers import ClapModel, ClapProcessor
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_src = _resolve_local_clap_dir(v)
            processor = ClapProcessor.from_pretrained(model_src, local_files_only=True)
            model = ClapModel.from_pretrained(model_src, local_files_only=True).to(device)
            model.eval()
            cache["model"] = model
            cache["processor"] = processor
            cache["device"] = device
            cache["model_src"] = model_src
            return model, processor, device
        except Exception as e:
            print(f"[clap_scorer] Warning: could not load {v} CLAP: {e}", flush=True)
            cache["failed"] = True
            return None, None, None


def _to_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state.mean(dim=1)
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unexpected CLAP output type: {type(out)}")


def _load_active_48k(wav_or_array, sr=48000, max_sec=5.0):
    import librosa
    if isinstance(wav_or_array, str):
        y, _ = librosa.load(wav_or_array, sr=sr, mono=True)
    else:
        y = np.asarray(wav_or_array, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 48000:
            y = librosa.resample(y, orig_sr=sr, target_sr=48000)
    if len(y) == 0:
        return np.zeros(48000, dtype=np.float32)
    win = int(round(max_sec * 48000))
    if len(y) > win:
        hop = max(1, int(0.5 * 48000))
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


def audio_embedding(wav_or_array, sr=48000, variant="unfused"):
    """Return L2-normalized 512-d float32 CLAP audio embedding, or None if unavailable."""
    model, processor, device = _get_clap(variant=variant)
    if model is None:
        return None
    y = _load_active_48k(wav_or_array, sr=sr, max_sec=5.0)
    with _LOCK:
        inputs = processor(audio=y, sampling_rate=48000, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            emb = _to_tensor(model.get_audio_features(**inputs))
            emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.squeeze(0).detach().cpu().numpy().astype(np.float32)


def clap_audio_similarity(ref_wav, cand_wav, sr=22050, variant="unfused"):
    """Return cosine similarity in [-1.0, 1.0] between ref and candidate audio, or None."""
    e_ref = audio_embedding(ref_wav, sr=sr if not isinstance(ref_wav, str) else 48000, variant=variant)
    e_cand = audio_embedding(cand_wav, sr=sr if not isinstance(cand_wav, str) else 48000, variant=variant)
    if e_ref is None or e_cand is None:
        return None
    return round(float(np.dot(e_ref, e_cand)), 4)


def get_seed_text_prototypes(seed_vocab, variant="unfused"):
    """Return L2-normalized multi-prompt CLAP text prototype matrix `(len(seed_vocab), 512)`."""
    model, processor, device = _get_clap(variant=variant)
    if model is None:
        return None
    _, cache = _cache_for(variant)
    missing = [s for s in seed_vocab if s not in cache["ensemble_embeds"]]
    if missing:
        with _LOCK:
            missing = [s for s in seed_vocab if s not in cache["ensemble_embeds"]]
            for s in missing:
                prompts = _SEED_PROMPT_ENSEMBLE.get(s, [_SEED_PROMPTS.get(s, s.replace("_", " "))])
                t_in = processor(text=prompts, return_tensors="pt", padding=True)
                t_in = {k: v.to(device) for k, v in t_in.items() if isinstance(v, torch.Tensor)}
                with torch.no_grad():
                    t_emb = _to_tensor(model.get_text_features(**t_in))
                    t_emb = torch.nn.functional.normalize(t_emb, dim=-1)
                    proto = torch.nn.functional.normalize(t_emb.mean(dim=0, keepdim=True), dim=-1)
                cache["ensemble_embeds"][s] = proto.squeeze(0).detach().cpu().numpy().astype(np.float32)
    return np.stack([cache["ensemble_embeds"][s] for s in seed_vocab], axis=0).astype(np.float32)


def clap_text_sim_vector(clap_emb, seed_vocab, variant="unfused"):
    """Return raw cosine similarities `(len(seed_vocab),)` between an audio CLAP embedding and seed prototypes."""
    if clap_emb is None:
        return np.zeros(len(seed_vocab), dtype=np.float32)
    protos = get_seed_text_prototypes(seed_vocab, variant=variant)
    if protos is None:
        return np.zeros(len(seed_vocab), dtype=np.float32)
    e = np.asarray(clap_emb, dtype=np.float32)
    e = e / (float(np.linalg.norm(e)) + 1e-8)
    return (protos @ e).astype(np.float32)


def clap_classify_seed(wav_path, allowed_seeds, variant="unfused"):
    """Zero-shot multi-prompt CLAP audio-text probability distribution over `allowed_seeds`."""
    model, processor, device = _get_clap(variant=variant)
    if model is None or not allowed_seeds:
        return {s: 1.0 / max(1, len(allowed_seeds)) for s in allowed_seeds}
    e_aud = audio_embedding(wav_path, variant=variant)
    if e_aud is None:
        return {s: 1.0 / max(1, len(allowed_seeds)) for s in allowed_seeds}

    sims = clap_text_sim_vector(e_aud, allowed_seeds, variant=variant).astype(np.float64)
    logits = (sims - sims.max()) * 18.0
    probs = np.exp(logits)
    probs /= probs.sum() + 1e-12
    return {s: round(float(p), 4) for s, p in zip(allowed_seeds, probs)}


if __name__ == "__main__":
    import json
    test_wav = os.path.join(_cache_env.WORKSPACE, "stems", "pilot_01_acoustic_guitar", "guitar.flac")
    if not os.path.isfile(test_wav):
        test_wav = os.path.join(_cache_env.WORKSPACE, "stems", "韦礼安 - 女孩", "guitar.flac")
    emb = audio_embedding(test_wav)
    probs = clap_classify_seed(test_wav, list(_SEED_PROMPTS.keys()))
    print(json.dumps({
        "model": CLAP_MUSIC_ID if has_clap_music() else CLAP_MODEL_ID,
        "has_clap_music": has_clap_music(),
        "emb_shape": list(emb.shape) if emb is not None else None,
        "test_wav": test_wav,
        "zero_shot_probs": probs,
    }, ensure_ascii=False, indent=2))
