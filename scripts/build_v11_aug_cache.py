"""Build leak-free Stem-Artifact Domain Augmentation cache for deep_v11.

Addresses the solo-vs-multi-track-mix domain gap diagnosed in deep_v10:
  - Newly harvested Internet Archive stems (`is_v9_gold=False`) are clean solo recordings,
    whereas production Electone inputs (`gold84`, `韦礼安 - 女孩`) are BS-RoFormer separated
    stems carrying room reverb, light percussive/band bleed, dynamic compression, and
    mild spectral comb/notch coloration.
  - For every verified trajectory `tid` in `real_traj_cache_v10.npz`, generates 2
    deterministic, donor-free (zero cross-song audio mixing -> mathematically zero
    fold leakage!) stem-artifact augmented audio views and extracts exact
    `ac(84) + CLAP-Music(512) + CLAP-Unfused(512) + MERT(13x768)` features on GPU.
  - Strictly keyed by `orig_tid` and `song`: `train_deep_v11.py` ONLY ever loads
    augmented rows whose `song` is strictly inside the training fold.
"""
import glob
import json
import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import audio_features as af  # noqa: E402
import clap_scorer as cs  # noqa: E402
import mert_encoder as me  # noqa: E402
import perceptual_eval as pe  # noqa: E402
import tone_paths  # noqa: E402

DATASET_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "datasets")
V10_CACHE = os.path.join(DATASET_DIR, "real_traj_cache_v10.npz")
V11_AUG_CACHE = os.path.join(DATASET_DIR, "real_aug_cache_v11.npz")
CLEAN_V10_DIR = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "runs_v10", "cleaned")


def _find_stem_wav(song, stem, traj_wav_map):
    key = (str(song), str(stem))
    if key in traj_wav_map and os.path.isfile(traj_wav_map[key]):
        return traj_wav_map[key]
    slug = tone_paths.song_slug(song)
    cands = [
        os.path.join(CLEAN_V10_DIR, f"{slug}_{stem}.wav"),
        os.path.join(CLEAN_V10_DIR, slug, f"{stem}_clean.wav"),
        os.path.join(_cache_env.WORKSPACE, "stems", song, f"{stem}.wav"),
        os.path.join(_cache_env.WORKSPACE, "stems", song, f"{stem}.flac"),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    # Glob fallback under runs_v10/cleaned
    gl = glob.glob(os.path.join(CLEAN_V10_DIR, f"*{slug}*{stem}*.wav"))
    if gl:
        return gl[0]
    return None


def _build_traj_wav_map():
    wmap = {}
    for dname in ("trajectories_v5", "trajectories_v6", "trajectories_v7", "trajectories_v8", "trajectories_v9"):
        troot = os.path.join(_cache_env.WORKSPACE, "ai_trainer", dname)
        if not os.path.isdir(troot):
            continue
        for tp in glob.glob(os.path.join(troot, "*", "*_trajectory.json")):
            try:
                d = json.load(open(tp, encoding="utf-8"))
                tr = d.get("trajectory", [])
                if not tr:
                    continue
                cw = tr[int(d.get("winner_idx", 0))].get("cleaned_wav")
                if cw and os.path.isfile(cw):
                    wmap[(str(d.get("song", "")), str(d.get("stem", "")))] = cw
            except Exception:
                continue
    return wmap


def _pink_noise(rng, n):
    """Simple 1/f spectral-shaped noise via FFT."""
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0)
    f[0] = 1.0
    W = W / np.sqrt(f)
    p = np.fft.irfft(W, n=n)
    p /= (np.sqrt(np.mean(p ** 2)) + 1e-12)
    return p.astype(np.float32)


def _augment_stem_view(y_48k, sr, view_id, seed_int):
    """Apply realistic BS-RoFormer separation artifacts (donor-free, zero cross-song leakage)."""
    from pedalboard import (
        Pedalboard, Reverb, Compressor, PeakFilter,
        HighpassFilter, LowpassFilter, LowShelfFilter, HighShelfFilter,
    )
    rng = np.random.default_rng(seed_int)
    y = np.asarray(y_48k, dtype=np.float32)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8

    if view_id == 0:
        # View 0: Multi-track room reverb + subtle percussive/room bleed + separation notch + compression
        room = float(rng.uniform(0.30, 0.65))
        wet = float(rng.uniform(0.12, 0.28))
        notch_f = float(rng.uniform(380.0, 4200.0))
        notch_db = float(rng.uniform(-7.0, -3.5))
        board = Pedalboard([
            PeakFilter(cutoff_frequency_hz=notch_f, gain_db=notch_db, q=2.2),
            Reverb(room_size=room, damping=float(rng.uniform(0.45, 0.72)), wet_level=wet, dry_level=1.0),
            Compressor(threshold_db=-18.0, ratio=float(rng.uniform(2.0, 3.8)), attack_ms=10.0, release_ms=120.0),
        ])
        out = board(y[None, :], sr)[0]

        # Subtle synthetic percussive/mix residual bleed at -20..-14 dB (no other song leaked!)
        bleed_db = float(rng.uniform(-20.0, -14.0))
        bleed_amp = rms * (10.0 ** (bleed_db / 20.0))
        pink = _pink_noise(rng, len(out))
        sos_bp = butter(2, [120.0 / (0.5 * sr), 5500.0 / (0.5 * sr)], btype="band", output="sos")
        bleed = sosfilt(sos_bp, pink).astype(np.float32)
        # Add soft rhythmic transient pulses (simulates drum hi-hat/kick leakage in separated stems)
        n_hits = int(rng.integers(6, 14))
        for _ in range(n_hits):
            pos = int(rng.integers(0, max(1, len(out) - 4096)))
            hlen = min(4096, len(out) - pos)
            t_h = np.arange(hlen, dtype=np.float32) / sr
            bleed[pos:pos + hlen] += rng.standard_normal(hlen).astype(np.float32) * np.exp(-t_h / 0.025) * 0.9
        bleed /= (float(np.sqrt(np.mean(bleed ** 2))) + 1e-8)
        out = out + bleed * bleed_amp
    else:
        # View 1: Vintage recording EQ tilt + separation bandwidth edge + subtle comb echo
        ls_db = float(rng.uniform(-4.5, 4.5))
        hs_db = float(rng.uniform(-5.5, 4.5))
        hp_f = float(rng.uniform(45.0, 125.0))
        lp_f = float(rng.uniform(5500.0, 11500.0))
        board = Pedalboard([
            HighpassFilter(cutoff_frequency_hz=hp_f),
            LowpassFilter(cutoff_frequency_hz=lp_f),
            LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=ls_db),
            HighShelfFilter(cutoff_frequency_hz=3200.0, gain_db=hs_db),
            Reverb(room_size=float(rng.uniform(0.18, 0.45)), damping=0.60, wet_level=float(rng.uniform(0.06, 0.18)), dry_level=1.0),
        ])
        out = board(y[None, :], sr)[0]
        # Tiny separation phase/early-reflection comb at -16 dB
        delay = int(rng.uniform(0.010, 0.022) * sr)
        if delay < len(out):
            echo = np.zeros_like(out)
            echo[delay:] = out[:-delay] * float(rng.uniform(0.10, 0.18))
            out = out + echo

    # Match RMS cleanly and guard against clipping
    out_rms = float(np.sqrt(np.mean(out ** 2))) + 1e-8
    out = out * (rms / out_rms)
    pk = float(np.max(np.abs(out))) + 1e-8
    if pk > 0.95:
        out = out * (0.92 / pk)
    return out.astype(np.float32)


def build_aug_cache(n_views=2):
    import librosa
    t0 = time.perf_counter()
    c = dict(np.load(V10_CACHE, allow_pickle=True))
    N = len(c["songs"])
    songs = c["songs"]
    stems = c["stems"]
    s_mask = c["s_mask"]
    is_gold = c["is_v9_gold"]

    traj_wav_map = _build_traj_wav_map()

    # Warm GPU models once
    cs._get_clap(variant="music")
    cs._get_clap(variant="unfused")
    me._get_mert()

    orig_tids, aug_songs, aug_views = [], [], []
    ac_list, cm_list, cu_list, mert_list = [], [], [], []
    missing = 0

    for tid in range(N):
        if float(s_mask[tid]) < 0.5:
            continue
        sg = str(songs[tid])
        st = str(stems[tid])
        wp = _find_stem_wav(sg, st, traj_wav_map)
        if not wp:
            missing += 1
            continue
        try:
            # Load loudest 5.5s slice at 48 kHz (native CLAP SR)
            y48, _ = librosa.load(wp, sr=48000, mono=True)
            win48 = int(5.5 * 48000)
            if len(y48) > win48:
                hop = int(0.5 * 48000)
                best_i, best_e = 0, -1.0
                for i in range(0, len(y48) - win48 + 1, hop):
                    e = float(np.mean(y48[i:i + win48] ** 2))
                    if e > best_e:
                        best_e, best_i = e, i
                y48 = y48[best_i:best_i + win48]
            if len(y48) < 24000:
                continue

            for vid in range(n_views):
                y_aug48 = _augment_stem_view(y48, 48000, vid, seed_int=10000 + tid * 31 + vid)
                y_aug22 = librosa.resample(y_aug48, orig_sr=48000, target_sr=22050)
                y_aug24 = librosa.resample(y_aug48, orig_sr=48000, target_sr=24000)

                ac_v = af.extract_features(y_aug22.astype(np.float64), sr=22050).astype(np.float32)
                cm_v = cs.audio_embedding(y_aug48, sr=48000, variant="music")
                cu_v = cs.audio_embedding(y_aug48, sr=48000, variant="unfused")
                me_v = me.layer_embeddings(y_aug24, sr=24000)
                if cm_v is None or cu_v is None or me_v is None:
                    continue

                orig_tids.append(int(tid))
                aug_songs.append(sg)
                aug_views.append(int(vid))
                ac_list.append(ac_v)
                cm_list.append(cm_v.astype(np.float32))
                cu_list.append(cu_v.astype(np.float32))
                mert_list.append(me_v.astype(np.float32))
        except Exception as e:
            print(f"  [warn] tid={tid} {sg}|{st}: {e}", flush=True)
            continue

        if (tid + 1) % 30 == 0 or tid == N - 1:
            print(f"  [{tid+1:3d}/{N}] built {len(orig_tids)} augmented stem views ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez_compressed(
        V11_AUG_CACHE,
        orig_tid=np.array(orig_tids, dtype=np.int64),
        songs=np.array(aug_songs, dtype=object),
        view_id=np.array(aug_views, dtype=np.int64),
        ac=np.stack(ac_list, axis=0).astype(np.float32),
        clap=np.stack(cm_list, axis=0).astype(np.float32),
        clap_unfused=np.stack(cu_list, axis=0).astype(np.float32),
        mert=np.stack(mert_list, axis=0).astype(np.float32),
    )
    print(f"[v11 aug cache] Saved {len(orig_tids)} views (missing={missing}) -> {V11_AUG_CACHE} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    build_aug_cache(n_views=2)
