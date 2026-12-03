"""Download 20 diverse 60s global-instrument tracks from Internet Archive for Phase 1.3."""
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
DL_CACHE = os.path.join(_cache_env.CACHE_ROOT, "p13b_dl")

PRIOR_USED_IDS = {
    "NS019", "jpt007", "lili_piano_sonate_1st_mvt", "sax-and-sex",
    "UmphreysMcGee_GATheatre_2-28-07", "YaelBat-shimonAndArielBurger-Improvisations",
    "free_music_by_eatme", "Classwar_Karaoke_-_0024_Survey-15527",
    "ca488_g", "in-the-style-of-space-laserdance-ken-martina-from-ovvod7-tiv44-001-100",
    "musical-selections-from-garrison-keillors-a-prairie-home-companion-vol.-2",
    "mz001_Mademoi_Selle", "Back_To_The_Sea-8076", "Flowsdorfs_FreeFlow_Music",
    "TheWeldWithMarkTrichkaAndcashvilleNick", "3x13_-_a_summer_spent_inside",
    "100-best-of-classical-songs-2022", "MusicFromBaroquePeriod",
    "50_best_loved_works_by_vivaldi", "dg_20240827",
}

TARGETS = [
    ("p13b_01_trumpet_jazz.wav", "trumpet jazz solo instrumental mediatype:audio"),
    ("p13b_02_clarinet_classical.wav", "clarinet solo classical instrumental mediatype:audio"),
    ("p13b_03_string_quartet.wav", "string quartet classical instrumental mediatype:audio"),
    ("p13b_04_harp_celtic.wav", "celtic harp solo instrumental mediatype:audio"),
    ("p13b_05_organ_pipe.wav", "pipe organ solo classical mediatype:audio"),
    ("p13b_06_accordion_tango.wav", "accordion bandoneon tango instrumental mediatype:audio"),
    ("p13b_07_guitar_steel.wav", "steel string acoustic guitar instrumental mediatype:audio"),
    ("p13b_08_guitar_flamenco.wav", "flamenco guitar solo instrumental mediatype:audio"),
    ("p13b_09_piano_romantic.wav", "debussy piano solo instrumental mediatype:audio"),
    ("p13b_10_piano_ragtime.wav", "ragtime piano solo instrumental mediatype:audio"),
    ("p13b_11_ep_soul.wav", "wurlitzer electric piano instrumental mediatype:audio"),
    ("p13b_12_alto_sax.wav", "alto saxophone jazz instrumental mediatype:audio"),
    ("p13b_13_oboe_woodwind.wav", "oboe concerto classical instrumental mediatype:audio"),
    ("p13b_14_pan_flute.wav", "pan flute bamboo flute instrumental mediatype:audio"),
    ("p13b_15_guzheng_erhu.wav", "guzheng chinese traditional instrumental mediatype:audio"),
    ("p13b_16_sitar_oud.wav", "sitar oud instrumental world music mediatype:audio"),
    ("p13b_17_funk_bass.wav", "funk bass instrumental groove mediatype:audio"),
    ("p13b_18_jazz_bass.wav", "double bass jazz instrumental mediatype:audio"),
    ("p13b_19_synth_ambient.wav", "analog synthesizer ambient instrumental mediatype:audio"),
    ("p13b_20_chamber_pop.wav", "acoustic chamber folk instrumental mediatype:audio"),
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
            print(f"[skip] {out_name} already exists ({dur}s, {rms_db} dBFS)", flush=True)
            return {"name": out_name, "status": "cached", "dur_s": dur, "rms_dbfs": rms_db}

    params = urllib.parse.urlencode({
        "q": query,
        "fl[]": "identifier",
        "sort[]": "downloads desc",
        "rows": 20,
        "page": 1,
        "output": "json",
    })
    data = _get_json(f"https://archive.org/advancedsearch.php?{params}")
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
            print(f"[fetch] {out_name} <- {ident}/{cand}", flush=True)
            _download_file(dl_url, tmp_src)
            cmd = [
                FFMPEG, "-y", "-v", "error",
                "-i", tmp_src, "-t", "60", "-ac", "2", "-ar", "44100",
                out_wav,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not os.path.isfile(out_wav):
                continue
            ok, dur, rms_db = _check_wav(out_wav)
            if ok:
                used_ids.add(ident)
                print(f"  [ok] {out_name} ({dur}s, {rms_db} dBFS)", flush=True)
                return {"name": out_name, "status": "downloaded", "id": ident,
                        "file": cand, "dur_s": dur, "rms_dbfs": rms_db}
        except Exception as e:
            print(f"  [warn] {ident} failed: {e}", flush=True)
        finally:
            if os.path.isfile(tmp_src):
                os.unlink(tmp_src)

    return {"name": out_name, "status": "failed", "query": query}


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    used_ids = set(PRIOR_USED_IDS)
    results = []
    for out_name, query in TARGETS:
        results.append(fetch_one(out_name, query, used_ids))
    if os.path.isdir(DL_CACHE):
        shutil.rmtree(DL_CACHE, ignore_errors=True)
    ok_cnt = sum(1 for r in results if r["status"] in ("downloaded", "cached"))
    print(f"Completed: {ok_cnt}/{len(TARGETS)} valid tracks", flush=True)
    if ok_cnt < 16:
        raise RuntimeError(f"Only {ok_cnt}/20 tracks downloaded")


if __name__ == "__main__":
    main()
