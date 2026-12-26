"""High-precision parallel fetcher & BS-RoFormer separator for deep_v10 real-track expansion.

Scales our real verified dataset from ~69 songs (5-7 per scarce seed) to ~160-180 songs
(14-20+ distinct real songs per class across all 11 CC0 seeds), using:
  1. Diverse Internet Archive queries across all 11 instrument classes (deduplicated against v8).
  2. Pre-separation CLAP-Music zero-shot + vocal-rejection screening.
  3. Single-load GPU BS-RoFormer batch separation (`roformer-model-bs-roformer-sw-by-jarredou`).
  4. Post-separation stem-level verification (CLAP-Music + activity + bleed exclusion).

All assets remain strictly under `workspace/` (.gitignore'd).
"""
import argparse
import concurrent.futures
import glob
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
import infer_student as ist  # noqa: E402

ROOT = _cache_env.ROOT
WS = _cache_env.WORKSPACE
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg.exe")
AUDIO_DIR = os.path.join(WS, "audio")
STEMS_ROOT = os.path.join(WS, "stems")
DL_CACHE = os.path.join(_cache_env.CACHE_ROOT, "v10_dl")
MANIFEST_PATH = os.path.join(WS, "ai_trainer", "verified_stem_seeds.json")
V8_META = os.path.join(WS, "ai_trainer", "v8_tracks_manifest.json")
V10_META = os.path.join(WS, "ai_trainer", "v10_tracks_manifest.json")
MODEL_NAME = "roformer-model-bs-roformer-sw-by-jarredou"

# Target NEW verified tracks per seed class (adds on top of existing 69 songs)
SEED_PLANS = [
    ("piano", 9, [
        'title:("solo piano" OR "piano solo") AND mediatype:audio',
        'title:("chopin nocturne" OR "debussy piano" OR "satie gymnop") AND mediatype:audio',
        'title:("jazz piano solo" OR "piano improvisation" OR "grand piano") AND mediatype:audio',
    ]),
    ("electric_piano", 10, [
        'title:("fender rhodes" OR "rhodes piano" OR "rhodes solo") AND mediatype:audio',
        'title:("wurlitzer" OR "electric piano" OR "epiano") AND mediatype:audio',
        'title:("rhodes jazz" OR "rhodes chords" OR "rhodes funk") AND mediatype:audio',
    ]),
    ("acoustic_guitar", 8, [
        'title:("fingerstyle guitar" OR "classical guitar solo") AND mediatype:audio',
        'title:("acoustic guitar solo" OR "nylon guitar" OR "guitar etude") AND mediatype:audio',
        'title:("flamenco guitar" OR "steel string guitar") AND mediatype:audio',
    ]),
    ("electric_guitar", 11, [
        'title:("jazz guitar solo" OR "solo jazz guitar" OR "clean electric guitar") AND mediatype:audio',
        'title:("electric guitar solo" OR "blues guitar solo" OR "archtop guitar") AND mediatype:audio',
        'title:("stratocaster" OR "telecaster" OR "gibson es" OR "guitar riff") AND mediatype:audio',
    ]),
    ("bass", 6, [
        'title:("bass solo" OR "solo bass" OR "double bass solo") AND mediatype:audio',
        'title:("electric bass" OR "bass guitar solo" OR "walking bass") AND mediatype:audio',
    ]),
    ("violin", 10, [
        'title:("solo violin" OR "violin solo") AND mediatype:audio',
        'title:("violin sonata" OR "violin partita" OR "paganini caprice") AND mediatype:audio',
        'title:("violin classical" OR "fiddle solo" OR "bach violin") AND mediatype:audio',
    ]),
    ("strings_ensemble", 10, [
        'title:("string quartet" OR "string quintet") AND mediatype:audio',
        'title:("string orchestra" OR "chamber strings" OR "adagio for strings") AND mediatype:audio',
        'title:("cello ensemble" OR "baroque strings" OR "serenade for strings") AND mediatype:audio',
    ]),
    ("flute", 10, [
        'title:("solo flute" OR "flute solo" OR "flute sonata") AND mediatype:audio',
        'title:("bach flute" OR "mozart flute" OR "concert flute") AND mediatype:audio',
        'title:("flute classical" OR "wooden flute" OR "pan flute") AND mediatype:audio',
    ]),
    ("saxophone", 10, [
        'title:("solo saxophone" OR "saxophone solo" OR "sax solo") AND mediatype:audio',
        'title:("tenor saxophone" OR "alto saxophone" OR "jazz saxophone") AND mediatype:audio',
        'title:("saxophone ballad" OR "soprano saxophone") AND mediatype:audio',
    ]),
    ("trumpet", 10, [
        'title:("trumpet solo" OR "solo trumpet" OR "jazz trumpet") AND mediatype:audio',
        'title:("trumpet concerto" OR "baroque trumpet" OR "trumpet sonata") AND mediatype:audio',
        'title:("flugelhorn" OR "cornet solo" OR "brass trumpet") AND mediatype:audio',
    ]),
    ("organ", 10, [
        'title:("pipe organ" OR "church organ" OR "organ solo") AND mediatype:audio',
        'title:("bach organ" OR "organ fugue" OR "organ prelude") AND mediatype:audio',
        'title:("hammond organ" OR "b3 organ" OR "jazz organ") AND mediatype:audio',
    ]),
]

ALL_SEEDS = list(cs._SEED_PROMPTS.keys())
ACCEPT_TOP2 = {
    "piano": {"piano", "electric_piano"},
    "electric_piano": {"electric_piano", "piano"},
    "acoustic_guitar": {"acoustic_guitar", "electric_guitar"},
    "electric_guitar": {"electric_guitar", "acoustic_guitar"},
    "bass": {"bass"},
    "violin": {"violin", "strings_ensemble"},
    "strings_ensemble": {"strings_ensemble", "violin"},
    "flute": {"flute"},
    "saxophone": {"saxophone", "trumpet"},
    "trumpet": {"trumpet", "saxophone"},
    "organ": {"organ"},
}

_SAVE_LOCK = threading.Lock()


def _get_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "electone-ai-tone-router/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url, dst, timeout=22):
    req = urllib.request.Request(url, headers={"User-Agent": "electone-ai-tone-router/2.0"})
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
    probs = cs.clap_classify_seed(wav_path, ALL_SEEDS)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top1_s, top1_p = ranked[0]
    top2_s, _ = ranked[1]
    t_prob = probs.get(target_seed, 0.0)
    ok = (
        (top1_s == target_seed and top1_p >= 0.28)
        or (top1_s in ACCEPT_TOP2.get(target_seed, {target_seed}) and t_prob >= 0.24)
        or (top2_s == target_seed and t_prob >= 0.25)
    )
    return ok, t_prob, ranked[:3]


def _pick_audio_file(files):
    bad_kw = (
        "speech", "interview", "lecture", "talk", "intro", "commentary",
        "karaoke", "vocal", "overture", "singing", "choir", "chorus", "opera",
        "narration", "story", "podcast", "sermon",
    )
    for ext_pref in (".mp3", ".ogg", ".flac", ".wav"):
        for f in files:
            name = f.get("name", "")
            low = name.lower()
            if not low.endswith(ext_pref):
                continue
            if any(b in low for b in bad_kw):
                continue
            size = int(f.get("size") or 0)
            if 180_000 <= size <= 8_500_000:
                return name
    return None


def fetch_seed_class(target_seed, need_n, queries, results, used_ids):
    with _SAVE_LOCK:
        got = sum(1 for r in results if r["target_seed"] == target_seed)
    print(f"=== [v10 {target_seed}] start: have {got}/{need_n} ===", flush=True)
    if got >= need_n:
        return

    cand_ids = []
    for q in queries:
        for page in (1, 2):
            params = urllib.parse.urlencode({
                "q": q, "fl[]": "identifier,title", "sort[]": "downloads desc",
                "rows": 35, "page": page, "output": "json",
            })
            try:
                data = _get_json(f"https://archive.org/advancedsearch.php?{params}")
                for doc in data.get("response", {}).get("docs", []):
                    ident = doc.get("identifier")
                    title = str(doc.get("title", "")).lower()
                    if not ident or ident in used_ids or ident in cand_ids:
                        continue
                    if any(b in title for b in (
                        "karaoke", "audiobook", "lecture", "podcast", "sermon",
                        "speech", "overture", "symphony", "opera", "choir", "vocal",
                    )):
                        continue
                    cand_ids.append(ident)
            except Exception:
                pass
            if len(cand_ids) >= need_n * 7:
                break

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

        safe_base = "".join(c if c.isalnum() or c in "._-" else "_" for c in os.path.basename(fname))[:40]
        tmp_src = os.path.join(DL_CACHE, f"{target_seed}_{ident[:20]}_{safe_base}")
        tmp_wav = os.path.join(DL_CACHE, f"{target_seed}_{ident[:20]}_probe.wav")
        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
        try:
            _download_file(dl_url, tmp_src, timeout=20)
            cmd = [FFMPEG, "-y", "-v", "error", "-ss", "12", "-i", tmp_src, "-t", "34", "-ac", "2", "-ar", "44100", tmp_wav]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=22)
            if res.returncode != 0 or not os.path.isfile(tmp_wav):
                cmd0 = [FFMPEG, "-y", "-v", "error", "-i", tmp_src, "-t", "34", "-ac", "2", "-ar", "44100", tmp_wav]
                subprocess.run(cmd0, capture_output=True, text=True, timeout=22)
            if not os.path.isfile(tmp_wav):
                continue
            ok_aud, dur, rms_db = _check_wav(tmp_wav)
            if not ok_aud:
                continue
            ok_clap, t_prob, top3 = _clap_verify(tmp_wav, target_seed)
            if not ok_clap:
                continue
            with _SAVE_LOCK:
                cur_n = sum(1 for r in results if r["target_seed"] == target_seed)
                if cur_n >= need_n or ident in used_ids:
                    continue
                slug = f"v10_{target_seed}_{cur_n + 1:02d}"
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
                with open(V10_META, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"  [ACCEPT] {slug} <- {ident[:28]} ({dur}s, {rms_db}dB, clap={t_prob:.2f})", flush=True)
        except Exception:
            pass
        finally:
            for p in (tmp_src, tmp_wav):
                if os.path.isfile(p):
                    try:
                        os.unlink(p)
                    except Exception:
                        pass


def separate_batch(songs_to_sep):
    if not songs_to_sep:
        print("All v10 songs already separated.", flush=True)
        return
    # Process in chunks of 32 so staging disk usage stays small
    infer_exe = os.path.join(ROOT, ".venv", "Scripts", "bs-roformer-infer.exe")
    model_dir = os.path.join(WS, "models")
    ckpt_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*.ckpt"))
    cfg_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*aligned*.yaml"))
    if not cfg_list:
        cfg_list = glob.glob(os.path.join(model_dir, MODEL_NAME, "*.yaml"))

    env = os.environ.copy()
    env["PATH"] = os.path.join(ROOT, "tools") + ";" + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    chunk_size = 36
    for ci in range(0, len(songs_to_sep), chunk_size):
        chunk = songs_to_sep[ci:ci + chunk_size]
        staging = os.path.join(STEMS_ROOT, ".staging", "v10_batch")
        out_raw = os.path.join(STEMS_ROOT, ".staging", "v10_batch_out")
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(out_raw, ignore_errors=True)
        os.makedirs(staging, exist_ok=True)
        os.makedirs(out_raw, exist_ok=True)

        for song in chunk:
            src = os.path.join(AUDIO_DIR, f"{song}.wav")
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(staging, f"{song}.wav"))

        cmd = [
            infer_exe,
            "--input_folder", staging,
            "--store_dir", out_raw,
            "--model_path", ckpt_list[0],
            "--config_path", cfg_list[0],
            "--device", "cuda",
            "--output_format", "flac16",
        ]
        print(f"Running GPU BS-RoFormer batch ({ci + 1}..{ci + len(chunk)} / {len(songs_to_sep)})...", flush=True)
        res = subprocess.run(cmd, env=env, text=True)
        if res.returncode != 0:
            # Fallback to wav_float32 if flac writer unavailable
            cmd[-1] = "wav_float32"
            res = subprocess.run(cmd, env=env, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"bs-roformer-infer failed with exit code {res.returncode}")

        for song in chunk:
            dst_dir = os.path.join(STEMS_ROOT, song)
            os.makedirs(dst_dir, exist_ok=True)
            sub = os.path.join(out_raw, song)
            if os.path.isdir(sub):
                for fn in os.listdir(sub):
                    if fn.lower().endswith((".wav", ".flac")):
                        shutil.move(os.path.join(sub, fn), os.path.join(dst_dir, fn))
            else:
                for fn in os.listdir(out_raw):
                    if fn.startswith(f"{song}_") and fn.lower().endswith((".wav", ".flac")):
                        stem_name = fn[len(song) + 1:]
                        shutil.move(os.path.join(out_raw, fn), os.path.join(dst_dir, stem_name))

        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(out_raw, ignore_errors=True)


def register_verified_stems():
    v10_tracks = json.load(open(V10_META, encoding="utf-8"))
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    clap_var = "music" if cs.has_clap_music() else "unfused"
    cs._get_clap(variant=clap_var)
    print(f"[v10 register] Verifying separated stems with CLAP variant={clap_var}...", flush=True)

    added = 0
    for rec in v10_tracks:
        song = rec["song"]
        seed = rec["target_seed"]
        sdir = os.path.join(STEMS_ROOT, song)
        if not os.path.isdir(sdir):
            continue

        # Also check vocals activity; reject tracks dominated by vocals
        v_path = ist._find_stem(sdir, "vocals")
        v_rms = ist._stem_activity(v_path)[0] if v_path else -90.0

        cand_stems = ("bass",) if seed == "bass" else ("other", "piano", "guitar")
        cands = []
        for st in cand_stems:
            p = ist._find_stem(sdir, st)
            if not p:
                continue
            rms, loud = ist._stem_activity(p)
            if rms > -32.0 and loud >= 12.0:
                probs = cs.clap_classify_seed(p, ALL_SEEDS, variant=clap_var)
                ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
                tp = probs.get(seed, 0.0)
                cands.append((rms + 8.0 * tp, rms, loud, st, tp, ranked[0][0]))
        if not cands:
            continue
        cands.sort(reverse=True)
        _, best_rms, best_loud, best_stem, best_prob, top1_s = cands[0]
        # Reject if vocals are louder than the instrument stem by > 1.5 dB
        if v_rms > best_rms + 1.5 and v_rms > -24.0:
            continue
        # Strict post-separation CLAP-Music verification gate (ensures ultra-clean labels)
        ok_keep = (
            (top1_s == seed and best_prob >= 0.25)
            or (top1_s in ACCEPT_TOP2.get(seed, {seed}) and best_prob >= 0.22)
        )
        if not ok_keep or best_rms <= -30.5 or best_loud < 15.0:
            continue

        key = f"{song}|{best_stem}"
        manifest[key] = {
            "status": "verified",
            "seed": seed,
            "note": f"v10 CLAP-{clap_var} verified ({best_prob:.2f}, rms={best_rms:.1f}dB)",
        }
        added += 1
        for _, r2, _l2, st2, _p2, _t2 in cands[1:]:
            if best_rms - r2 >= 3.0:
                manifest[f"{song}|{st2}"] = {
                    "status": "bleed_exclude",
                    "seed": None,
                    "note": f"v10 secondary bleed of {best_stem}",
                }

    # Also register the 3 clean pre-existing workspace stems verified earlier
    for key, seed, note in [
        ("phase13_03_piano_chopin|piano", "piano", "Chopin solo piano (pre-existing stem)"),
        ("p13b_18_jazz_bass|bass", "bass", "Jazz bass (pre-existing stem)"),
        ("phase13_07_bass_jazz|bass", "bass", "Jazz bass (pre-existing stem)"),
    ]:
        s_name, st_name = key.split("|")
        if key not in manifest and ist._find_stem(os.path.join(STEMS_ROOT, s_name), st_name):
            manifest[key] = {"status": "verified", "seed": seed, "note": note}
            added += 1

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[v10 register] Added/updated {added} verified stems -> {MANIFEST_PATH}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--skip-sep", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply target count per class")
    args = ap.parse_args()

    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(V10_META), exist_ok=True)
    os.makedirs(DL_CACHE, exist_ok=True)
    cs._get_clap()

    used_ids = set()
    if os.path.isfile(V8_META):
        try:
            for r in json.load(open(V8_META, encoding="utf-8")):
                if r.get("id"):
                    used_ids.add(r["id"])
        except Exception:
            pass

    results = []
    if os.path.isfile(V10_META):
        try:
            for r in json.load(open(V10_META, encoding="utf-8")):
                if os.path.isfile(r.get("wav", "")):
                    results.append(r)
                    if r.get("id"):
                        used_ids.add(r["id"])
        except Exception:
            pass

    if not args.skip_fetch:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(fetch_seed_class, ts, max(1, int(round(nn * args.scale))), qs, results, used_ids)
                for ts, nn, qs in SEED_PLANS
            ]
            for fut in futs:
                fut.result()
        shutil.rmtree(DL_CACHE, ignore_errors=True)
        counts = {}
        for r in results:
            counts[r["target_seed"]] = counts.get(r["target_seed"], 0) + 1
        print(f"\n[v10 fetch DONE] {len(results)} tracks -> {counts}", flush=True)

    if not args.skip_sep and results:
        songs_to_sep = []
        for rec in results:
            song = rec["song"]
            sdir = os.path.join(STEMS_ROOT, song)
            has_stems = os.path.isdir(sdir) and any(
                ist._find_stem(sdir, st) is not None for st in ("piano", "guitar", "other", "bass")
            )
            if not has_stems:
                songs_to_sep.append(song)
        separate_batch(songs_to_sep)

    register_verified_stems()


if __name__ == "__main__":
    main()
