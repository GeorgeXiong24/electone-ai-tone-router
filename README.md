# electone-ai-tone-router

> 语言 / Language：[中文](README_zh.md)

Give a song name (or URL) — get a playable performance setup on your **Yamaha ELB-02 (STAGEA)**.
The project downloads audio, separates it into instrument stems locally on GPU, analyzes musical roles and timbres, and maps each keyboard (Upper / Lower / Pedal) to a playable Cantabile VST voice — combining deterministic DSP/sampling engines with a locally trained **AI Voice-Config Student Model** (`deep_v5`).

## Status

| Stage | State |
| --- | --- |
| Audio download (song name → wav) | Done |
| Stem separation (6 stems, local GPU) | Done |
| Separation failure detection & 24-bit FLAC archival | Done |
| Second-stage drum refinement (drums → 6 pieces) | Optional (`-RefineDrums`) |
| Live progress reporting | Done |
| Unified MIR analysis & Golden-Anchor / sampled / synth engines | Done |
| Objective evaluation suite (6 hard gates, <1.2 GB disk budget) | Done |
| Cantabile song generation & automatic import for ELB-02 | Done |
| DSH plugin `electone-tone-studio` (7 tools, 38-check selftest) | Done |
| AI Voice-Config Student Model (Phase 1.0–1.2, 8 CC0 seeds + domain randomization) | Done |
| Teacher–Student Distillation (Phase 1.3 `deep_v5`: offline CLAP + local DSP + Qwen/DeepSeek) | Done |
| Stage 2: Electone ELB-02 human-in-the-loop DPO fine-tuning | Next |

---

## Architecture Overview

The system has two complementary voice-building layers on top of the 6-stem separation frontend:

1. **Deterministic DSP & Cantabile Export (`analyze_song.py` → `build_song_tone.py` → `eval_tones.py` → `build-cantabile.py`)**
   - **Right-hand vocal-pop prior:** On vocal pop tracks (e.g. *韦礼安 - 女孩*) where vocals carry the melody and separated guitar stems contain strum/bleed artifacts, the right hand defaults to **Accurate-Salamander** concert grand piano (real per-note samples, velocity layers + air shelf), while the left hand plays register-separated accompaniment and the pedal plays bass.
   - **Strict hardware & path guarantees:** Song directories use deterministic ASCII pinyin slugs (`scripts/tone_paths.py`) and `right` / `left` / `pedal` subfolders because `sforzando`'s ARIA engine decodes `.sfz` paths using the Windows system code page. Every keyboard covers its full ELB-02 span (**49 / 49 / 20 keys**, MIDI channels **1 / 2 / 3**) with zero dead keys.

2. **AI Voice-Config Student Model ([student_model.py](scripts/student_model.py))**
   - **8 Registered CC0 SFZ Seeds:** `piano` (Accurate-Salamander), `electric_piano` (jRhodes3d), `acoustic_guitar` (Karoryfer), `bass` (Karoryfer), `violin` (VSCO-2-CE), `strings_ensemble` (VSCO-2-CE `ViolinEnsSusVib`), `flute` (VSCO-2-CE), `saxophone` (VCSL Tenor Sax).
   - **12-Parameter Bounded SFZ Schema ([voice_config_schema.py](scripts/voice_config_schema.py)):** Predicts LPF (`cutoff_hz`, `fil_veltrack`), HPF (`hpf_hz`), `amp_veltrack`, `ampeg_attack`, `ampeg_release`, and 3-band parametric EQ (`eq1/2/3_freq`, `eq1/2/3_db`), rendered 1:1 via `tools/sfizz/sfizz_render.exe` ([native_render.py](scripts/native_render.py)) with polyphonic CQT transcription for chordal stems.
   - **Timbre-Aware Evaluation & Offline CLAP ([perceptual_eval.py](scripts/perceptual_eval.py), [clap_scorer.py](scripts/clap_scorer.py)):** Evaluates LTAS/MR-STFT, MFCC 1..19 distance, onset attack-time delta, HPSS HPR, lag-tolerant RMS correlation, evaluation-only neutral `pedalboard.Reverb`, and offline `laion/clap-htsat-unfused` audio similarity. (See [model-building-plan.md](model-building-plan.md) for the training architecture and `deep_v5` benchmarks.)

---

## Quick Start

```powershell
# 1) Download + separate + archive to 24-bit FLAC (~370 MB per song)
scripts\download-audio.ps1 "韦礼安 - 女孩"

# 2) Unified MIR analysis
.venv\Scripts\python.exe scripts\analyze_song.py --song "韦礼安 - 女孩"

# 3) Build three-keyboard SFZ voices
.venv\Scripts\python.exe scripts\build_song_tone.py --song "韦礼安 - 女孩" --sfz-only

# 4) Objective evaluation (6 hard gates + acceptance)
.venv\Scripts\python.exe scripts\eval_tones.py --song "韦礼安 - 女孩"
.venv\Scripts\python.exe scripts\final_acceptance.py

# 5) Export & import Cantabile project
.venv\Scripts\python.exe scripts\build-cantabile.py --song "韦礼安 - 女孩" --verify
.venv\Scripts\python.exe scripts\import-cantabile.py --song "韦礼安 - 女孩"
```

---

## DSH Plugin: `electone-tone-studio`

`electone-tone-studio` wraps the deterministic build → evaluate → refine → export loop into 7 JSON tools (`tone_inspect_song`, `tone_plan_registration`, `tone_build_anchor_sfz`, `tone_build_stem_synth`, `tone_render_and_eval`, `tone_refine_patch`, `tone_export_cantabile`), alongside `surge-osc-plugin/` for live Surge XT OSC control ([surge-osc-plugin/README.md](surge-osc-plugin/README.md)).

```powershell
node electone-tone-studio\test\selftest.mjs          # offline selftest (38 checks)
pnpm dsh plugin --profile web add .\electone-tone-studio
```

---

## Separation Caveats

- **`other` is a residual bucket**, not an instrument (`other = mix − (vocals + drums + bass + guitar + piano)`). Measure its acoustic traits (attack time, sustain, spectral flatness, or CLAP similarity) before assigning a patch.
- **`piano` may be empty** even when a song has piano; its content may land in `other`, and Demucs can also leak piano/organ/EP bleed into `guitar`. `scripts/check-stems.py` flags `dumped` (`corr(other, mix) ≈ 1.0`), `energy-loss`, and `all-silent` windows automatically.
- **Drums refinement (`scripts/refine-stems.py`):** Uses MDX23C DrumSep to split drums into 6 pieces (`kick`, `snare`, `toms`, `hh`, `ride`, `crash`). On CPU this takes ~40 s for a 5-minute song.

---

## Requirements, Setup & Workspace

- **OS & Hardware:** Windows 10/11 (64-bit), Python 3.10+ (tested on 3.14), Git, NVIDIA GPU recommended (CUDA; CPU fallback via `-Cpu`).
- **Setup:** Run `.\scripts\setup-env.ps1` to create `.venv` with CUDA PyTorch and `bs-roformer-infer` (`audio-separator` is installed with `--no-deps` to avoid version conflicts). Place `yt-dlp.exe`, `ffmpeg.exe`, `ffprobe.exe` under `tools/` and `sfizz_render.exe` under `tools/sfizz/`.
- **Workspace Isolation:** All downloads, stems, model weights, caches, and AI artifacts stay inside `workspace/` (gitignored) via `scripts/_cache_env.py` and `scripts/common.ps1`:
  - `workspace/audio/`, `workspace/stems/`, `workspace/analysis/`, `workspace/tone/`, `workspace/cantabile/`
  - `workspace/models/` (BS-RoFormer-SW ~667 MB, MDX23C DrumSep ~417 MB — auto-downloaded on first run)
  - `workspace/cache/` (PyTorch, Numba, pip, and HuggingFace `laion/clap-htsat-unfused` ~614 MB)
  - `workspace/libraries/` (CC0 SFZ seed libraries) and `workspace/ai_trainer/` (datasets, checkpoints, trajectories, reports)

---

## Open-Source Resources

| Resource | Role | License |
| --- | --- | --- |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Audio download | Unlicense |
| [FFmpeg](https://ffmpeg.org/) | Audio conversion | LGPL/GPL |
| [PyTorch](https://pytorch.org/) / [transformers](https://github.com/huggingface/transformers) | Student training & offline CLAP (`laion/clap-htsat-unfused`) | BSD-3 / Apache-2.0 |
| [librosa](https://librosa.org/) / [pedalboard](https://github.com/spotify/pedalboard) | Acoustic features, CQT transcription, eval DSP | ISC / GPLv3 |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) / [bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) | 6-stem separation | MIT |
| [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | Optional drum sub-stem refinement | MIT |
| [sfizz](https://github.com/sfztools/sfizz) | 1:1 SFZ CLI renderer (`sfizz_render.exe`) | BSD-2-Clause |
| [Surge XT](https://surge-synthesizer.github.io/) / [Cantabile](https://www.cantabilesoftware.com/) | Synth / VST host | GPLv3 / commercial |

---

## Known Limitations

- **Headless VST state injection fails on this machine** (`sfizz` plays its built-in synth and `sforzando` renders silence under `pedalboard` headless state loading), so the AI pipeline renders **1:1 natively via `tools/sfizz/sfizz_render.exe`** (`scripts/native_render.py`).
- **`basic-pitch` and `pyworld` have no Python 3.14 wheels**, replaced by lightweight multi-F0 CQT peak-picking + `librosa.yin` (`scripts/voice_config_schema.py`) and harmonic+residual resynthesis (`scripts/anchor_resynth.py`).
- **Rare solo `other` stems in 1-shot inference:** Strict quality gating in `distill_student.py` (`match >= 5.5`, `local >= 55`) kept 28/50 trajectories, leaving sparse real `violin`/`flute` `other` examples for `seed_head`. Adding CLAP audio-to-audio fallback in `infer_student.py` and Stage 2 ELB-02 DPO are planned next.
- **YouTube bot checks:** Pass `-CookiesFromBrowser chrome` to `download-audio.ps1` if prompted. For personal use only.

---

## Scripts

| Script | Purpose |
| --- | --- |
| `download-audio.ps1`, `separate-stems.ps1` | Download audio, 6-stem GPU separation, quality check, 24-bit FLAC archival |
| `check-stems.py`, `refine-stems.py`, `archive-stems.py`, `disk_budget.py` | Stem failure detection, drum refinement, FLAC compression, `<1.2 GB` budget gate |
| `analyze_song.py`, `build_song_tone.py`, `eval_tones.py`, `final_acceptance.py` | Deterministic MIR frontend, 3-keyboard tone builder, 6-gate evaluation suite |
| `build-cantabile.py`, `cantabile_format.py`, `import-cantabile.py` | Cantabile `.cantabileSong` export, state serialization, auto-import |
| `clap_scorer.py`, `audio_features.py`, `perceptual_eval.py`, `stem_cleaner.py` | Offline CLAP scorer, 84-dim feature extractor, timbre-aware eval, bleed cleaner |
| `voice_config_schema.py`, `native_render.py`, `student_model.py`, `infer_student.py` | 12-param SFZ compiler + CQT transcription, `sfizz_render.exe` wrapper, Student model & 1-shot inference |
| `_cache_env.py`, `common.ps1`, `progress.py`, `setup-env.ps1`, `tone_paths.py` | Workspace/cache isolation, progress UI, environment setup, ASCII path slugs |

---

## Roadmap

- **Stage 2:** Live Yamaha ELB-02 human-in-the-loop DPO fine-tuning.
- **1-shot `other`-stem routing:** Add CLAP audio-to-audio seed scoring in `infer_student.py` for rare solo `other` stems.
- **Optional CC0 seed expansion:** Add CC0 `electric_guitar`, `trumpet`, and `organ` SFZ seeds.
- **Separation failure fallback:** Repair/replace `dumped` or `energy-loss` segments automatically.

## Related Docs

- [model-building-plan.md](model-building-plan.md) — AI Voice-Config training architecture & `deep_v5` results
- [prerequisites.md](prerequisites.md) / [prerequisites_zh.md](prerequisites_zh.md) — Yamaha ELB-02 hardware, Cantabile & AI prerequisites
