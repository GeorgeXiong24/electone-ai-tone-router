"""Download 8 clean, non-overlaid open-access pilot tracks from Internet Archive."""
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402

ROOT = _cache_env.ROOT
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg.exe")
AUDIO_DIR = os.path.join(_cache_env.WORKSPACE, "audio")
DL_CACHE = os.path.join(_cache_env.CACHE_ROOT, "open_dl")

TARGETS = [
    ("pilot_01_acoustic_guitar.wav", "acoustic guitar solo instrumental mediatype:audio"),
    ("pilot_02_classical_guitar.wav", "classical guitar solo instrumental mediatype:audio"),
    ("pilot_03_solo_piano.wav", "piano solo instrumental classical mediatype:audio"),
    ("pilot_04_piano_ballad.wav", "piano instrumental nocturne mediatype:audio"),
    ("pilot_05_saxophone.wav", "saxophone solo jazz instrumental mediatype:audio"),
    ("pilot_06_violin.wav", "violin solo classical instrumental mediatype:audio"),
    ("pilot_07_electric_piano.wav", "rhodes electric piano instrumental mediatype:audio"),
    ("pilot_08_flute_wind.wav", "flute solo instrumental classical mediatype:audio"),
]


def _get_json(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "electone-ai-tone-router/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url, dst, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "electone-ai-tone-router/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)


def _check_wav(wav_path):
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / float(sr)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    rms_db = 20.0 * float(np.log10(rms))
    return dur >= 15.0 and rms_db > -35.0, round(dur, 2), round(rms_db, 2)


def fetch_one(out_name, query, used_ids):
    out_wav = os.path.join(AUDIO_DIR, out_name)
    if os.path.isfile(out_wav):
        ok, dur, rms_db = _check_wav(out_wav)
        if ok:
            print(f"[skip] {out_name} already exists ({dur}s, {rms_db} dBFS)")
            return {"name": out_name, "status": "cached", "dur_s": dur, "rms_dbfs": rms_db}

    params = urllib.parse.urlencode({
        "q": query,
        "fl[]": "identifier",
        "sort[]": "downloads desc",
        "rows": 15,
        "page": 1,
        "output": "json",
    })
    search_url = f"https://archive.org/advancedsearch.php?{params}"
    data = _get_json(search_url)
    docs = data.get("response", {}).get("docs", [])

    for doc in docs:
        ident = doc.get("identifier")
        if not ident or ident in used_ids:
            continue
        try:
            meta = _get_json(f"https://archive.org/metadata/{ident}")
        except Exception:
            continue
        files = meta.get("files", [])
        # Prefer FLAC/WAV/MP3/OGG between 0.5 MB and 35 MB
        cand = None
        for ext_pref in (".flac", ".wav", ".mp3", ".ogg"):
            for f in files:
                name = f.get("name", "")
                if not name.lower().endswith(ext_pref):
                    continue
                size = int(f.get("size") or 0)
                if 400_000 <= size <= 35_000_000:
                    cand = name
                    break
            if cand:
                break
        if not cand:
            continue

        os.makedirs(DL_CACHE, exist_ok=True)
        tmp_src = os.path.join(DL_CACHE, f"{ident}_{os.path.basename(cand)}")
        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(cand)}"
        try:
            print(f"[fetch] {out_name} <- {ident}/{cand}")
            _download_file(dl_url, tmp_src)
            cmd = [
                FFMPEG, "-y", "-v", "error",
                "-i", tmp_src, "-t", "90", "-ac", "2", "-ar", "44100",
                out_wav,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not os.path.isfile(out_wav):
                continue
            ok, dur, rms_db = _check_wav(out_wav)
            if ok:
                used_ids.add(ident)
                print(f"  [ok] {out_name} ({dur}s, {rms_db} dBFS)")
                return {"name": out_name, "status": "downloaded", "id": ident,
                        "file": cand, "dur_s": dur, "rms_dbfs": rms_db}
        except Exception as e:
            print(f"  [warn] {ident} failed: {e}")
        finally:
            if os.path.isfile(tmp_src):
                os.unlink(tmp_src)

    raise RuntimeError(f"Could not fetch valid track for {out_name} ({query})")


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    used_ids = set()
    results = []
    for out_name, query in TARGETS:
        results.append(fetch_one(out_name, query, used_ids))
    if os.path.isdir(DL_CACHE):
        shutil.rmtree(DL_CACHE, ignore_errors=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
