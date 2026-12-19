"""Fast parallel CLAP-verified fetcher for scarce- & new-instrument real tracks (deep_v8)."""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cache_env  # noqa: E402
import clap_scorer as cs  # noqa: E402

ROOT = _cache_env.ROOT
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg.exe")
AUDIO_DIR = os.path.join(_cache_env.WORKSPACE, "audio")
DL_CACHE = os.path.join(_cache_env.CACHE_ROOT, "v8_dl")
META_OUT = os.path.join(_cache_env.WORKSPACE, "ai_trainer", "v8_tracks_manifest.json")

SEED_PLANS = [
    ("violin", 5, [
        'title:(violin solo) AND mediatype:audio',
        'title:(violin partita OR violin sonata) AND mediatype:audio',
    ]),
    ("flute", 4, [
        'title:("solo flute" OR "flute solo") AND mediatype:audio',
        'title:(syrinx flute OR "bach flute" OR "recorder solo") AND mediatype:audio',
        'title:(bansuri OR pan flute OR bamboo flute) AND mediatype:audio',
    ]),
    ("saxophone", 4, [
        'title:(saxophone) AND mediatype:audio',
        'title:("tenor sax" OR "alto sax") AND mediatype:audio',
    ]),
    ("strings_ensemble", 4, [
        'title:("string quartet") AND mediatype:audio',
        'title:("string orchestra" OR "serenade for strings") AND mediatype:audio',
    ]),
    ("electric_piano", 4, [
        'title:("fender rhodes" OR "electric piano" OR wurlitzer) AND mediatype:audio',
        'title:(rhodes jazz OR rhodes piano) AND mediatype:audio',
    ]),
    ("electric_guitar", 5, [
        'title:("jazz guitar" OR "electric guitar") AND mediatype:audio',
        'title:(guitar solo blues OR telecaster OR stratocaster) AND mediatype:audio',
    ]),
    ("trumpet", 5, [
        'title:("trumpet solo" OR "solo trumpet" OR "jazz trumpet") AND mediatype:audio',
        'title:("trumpet concerto" OR "baroque trumpet" OR flugelhorn) AND mediatype:audio',
    ]),
    ("organ", 5, [
        'title:("pipe organ" OR "church organ") AND mediatype:audio',
        'title:("bach organ" OR "toccata" organ OR "hammond organ") AND mediatype:audio',
    ]),
]

ALL_CLAP_SEEDS = list(cs._SEED_PROMPTS.keys())
ACCEPT_TOP2 = {
    "violin": {"violin", "strings_ensemble"},
    "flute": {"flute"},
    "saxophone": {"saxophone", "trumpet"},
    "strings_ensemble": {"strings_ensemble", "violin"},
    "electric_piano": {"electric_piano", "piano"},
    "electric_guitar": {"electric_guitar", "acoustic_guitar"},
    "trumpet": {"trumpet", "saxophone"},
    "organ": {"organ"},
}

_SAVE_LOCK = threading.Lock()


def _get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "electone-ai-tone-router/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url, dst, timeout=22):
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
    return dur >= 15.0 and rms_db > -34.0, round(dur, 2), round(rms_db, 2)


def _clap_verify(wav_path, target_seed):
    probs = cs.clap_classify_seed(wav_path, ALL_CLAP_SEEDS)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top1_s, top1_p = ranked[0]
    top2_s, _ = ranked[1]
    t_prob = probs.get(target_seed, 0.0)
    ok = (
        (top1_s == target_seed and top1_p >= 0.24)
        or (top1_s in ACCEPT_TOP2.get(target_seed, {target_seed}) and t_prob >= 0.20)
        or (top2_s == target_seed and t_prob >= 0.22)
    )
    return ok, t_prob, ranked[:3]


def _pick_audio_file(files):
    bad_kw = ("speech", "interview", "lecture", "talk", "intro", "commentary", "karaoke", "vocal", "overture")
    for ext_pref in (".mp3", ".ogg", ".flac", ".wav"):
        for f in files:
            name = f.get("name", "")
            low = name.lower()
            if not low.endswith(ext_pref):
                continue
            if any(b in low for b in bad_kw):
                continue
            size = int(f.get("size") or 0)
            if 180_000 <= size <= 7_500_000:
                return name
    return None


def fetch_seed_class(target_seed, need_n, queries, results, used_ids):
    with _SAVE_LOCK:
        got = sum(1 for r in results if r["target_seed"] == target_seed)
    print(f"=== [{target_seed}] start: have {got}/{need_n} ===", flush=True)
    if got >= need_n:
        return

    cand_ids = []
    for q in queries:
        params = urllib.parse.urlencode({
            "q": q, "fl[]": "identifier,title", "sort[]": "downloads desc",
            "rows": 30, "page": 1, "output": "json",
        })
        try:
            data = _get_json(f"https://archive.org/advancedsearch.php?{params}")
            for doc in data.get("response", {}).get("docs", []):
                ident = doc.get("identifier")
                title = str(doc.get("title", "")).lower()
                if not ident or ident in used_ids or ident in cand_ids:
                    continue
                if any(b in title for b in ("karaoke", "audiobook", "lecture", "podcast", "sermon", "speech", "overture")):
                    continue
                cand_ids.append(ident)
        except Exception:
            pass

    for ident in cand_ids:
        with _SAVE_LOCK:
            if sum(1 for r in results if r["target_seed"] == target_seed) >= need_n:
                break
            if ident in used_ids:
                continue
        try:
            meta = _get_json(f"https://archive.org/metadata/{ident}", timeout=12)
        except Exception:
            continue
        fname = _pick_audio_file(meta.get("files", []))
        if not fname:
            continue

        tmp_src = os.path.join(DL_CACHE, f"{target_seed}_{ident}_{os.path.basename(fname)}")
        tmp_wav = os.path.join(DL_CACHE, f"{target_seed}_{ident}_probe.wav")
        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
        try:
            _download_file(dl_url, tmp_src, timeout=22)
            cmd = [FFMPEG, "-y", "-v", "error", "-ss", "10", "-i", tmp_src, "-t", "36", "-ac", "2", "-ar", "44100", tmp_wav]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            if res.returncode != 0 or not os.path.isfile(tmp_wav):
                cmd0 = [FFMPEG, "-y", "-v", "error", "-i", tmp_src, "-t", "36", "-ac", "2", "-ar", "44100", tmp_wav]
                subprocess.run(cmd0, capture_output=True, text=True, timeout=25)
            if not os.path.isfile(tmp_wav):
                continue
            ok_aud, dur, rms_db = _check_wav(tmp_wav)
            if not ok_aud:
                continue
            ok_clap, t_prob, top3 = _clap_verify(tmp_wav, target_seed)
            if not ok_clap:
                print(f"  [reject {target_seed}] {ident[:28]} -> {t_prob:.2f} top={top3[0]}", flush=True)
                continue
            with _SAVE_LOCK:
                cur_n = sum(1 for r in results if r["target_seed"] == target_seed)
                if cur_n >= need_n or ident in used_ids:
                    continue
                slug = f"v8_{target_seed}_{cur_n + 1:02d}"
                out_wav = os.path.join(AUDIO_DIR, f"{slug}.wav")
                shutil.move(tmp_wav, out_wav)
                used_ids.add(ident)
                rec = {
                    "song": slug, "target_seed": target_seed, "status": "downloaded",
                    "id": ident, "file": fname, "wav": out_wav,
                    "dur_s": dur, "rms_dbfs": rms_db,
                    "clap_target_prob": round(float(t_prob), 4),
                    "clap_top3": top3,
                }
                results.append(rec)
                with open(META_OUT, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"  [ACCEPT] {slug} <- {ident[:30]} ({dur}s, {rms_db}dB, clap={t_prob:.2f})", flush=True)
        except Exception:
            pass
        finally:
            for p in (tmp_src, tmp_wav):
                if os.path.isfile(p):
                    try:
                        os.unlink(p)
                    except Exception:
                        pass


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(META_OUT), exist_ok=True)
    os.makedirs(DL_CACHE, exist_ok=True)
    cs._get_clap()

    used_ids = set()
    results = []
    if os.path.isfile(META_OUT):
        try:
            prev = json.load(open(META_OUT, encoding="utf-8"))
            for r in prev:
                if r.get("status") in ("cached", "downloaded") and os.path.isfile(r.get("wav", "")):
                    results.append(r)
                    if r.get("id"):
                        used_ids.add(r["id"])
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(fetch_seed_class, ts, nn, qs, results, used_ids)
            for ts, nn, qs in SEED_PLANS
        ]
        for fut in futs:
            fut.result()

    shutil.rmtree(DL_CACHE, ignore_errors=True)
    counts = {}
    for r in results:
        counts[r["target_seed"]] = counts.get(r["target_seed"], 0) + 1
    print(f"\nDONE: {len(results)} CLAP-verified tracks -> {counts}", flush=True)


if __name__ == "__main__":
    main()
