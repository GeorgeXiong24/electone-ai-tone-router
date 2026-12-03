# Electone AI Voice-Config Model — Training & Architecture Plan

## 1. Overview & Motivation

The current pure-DSP pipeline in `electone-ai-tone-router` has grown increasingly complex while still producing Cantabile plugin voices that often feel unrelated to the original separated instrument stems. Rather than stacking more brittle hand-tuned rules, this plan replaces the heuristic mapping layer with a **custom local AI model** trained via **teacher–student distillation** and **Electone-in-the-loop preference tuning**.

### Target Stack & Hardware
- **Local Training & Inference GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM).
- **Target Instrument:** Yamaha ELB-02 (STAGEA) via **Cantabile** (Upper = Channel 1, Lower = Channel 2, Pedal = Channel 3).
- **Plugin Targets:**
  - `sfizz` (`.sfz`) — primary sampler for real/acoustic stem-extracted voices and seed libraries.
  - `Vital` (`.vital` JSON) — wavetable/hybrid synth (supports custom wavetables extracted from audio).
  - `Surge XT` (`.fxp`) — virtual-analog/FM/subtractive synth for electronic parts.
  - *Optional fallback:* clean free SFZ seed libraries (e.g., Ample Guitar M Lite, VSCO2 strings/brass) when a separated stem is too polluted to sample directly.

---

## 2. End-to-End System Architecture

```
Separated Stems (BS-RoFormer: vocals, drums, bass, guitar, piano, other)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│ Stage A: Lightweight Stem Cleaner (~10–15% of modeling weight)        │
│  • Cross-stem Wiener/ratio bleed mask (suppresses drums/vocals)       │
│  • Segment gating (drops check-stems.py dumped/silent windows) + HPSS │
│  • Lightweight Clean-Note Anomaly Scorer + MAD outlier rejection      │
└───────────────────────────────────────────────────────────────────────┘
        │  Cleaned stem + verified note slices + robust DSP summary
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│ Stage B: Core Voice-Config Student Model (~85–90% of modeling weight) │
│  • Frozen pretrained audio encoder (MERT or CLAP, < 1 GB VRAM)        │
│  • Compact PyTorch Config Head (~5M–20M params, trained on RTX 5070)  │
│  • Outputs ONLY schema-validated, bounded Voice Config JSON           │
└───────────────────────────────────────────────────────────────────────┘
        │  Validated Voice Config JSON (never raw SFZ/FXP text)
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│ Deterministic Compiler & 1:1 Native Renderer                          │
│  • Compiles JSON -> .sfz / .vital / .fxp / .cantabileSong             │
│  • Renders candidate audio 1:1 via sfizz_render CLI & surgepy/Vital   │
└───────────────────────────────────────────────────────────────────────┘
```

### Stage A — Lightweight Stem Cleaner (~10–15% Weight)
Before any model extracts timbre or predicts parameters, Stage A removes stem bleed and anomalies:
1. **Cross-Stem Bleed Masking:** Uses the sibling stems (`drums`, `vocals`, etc.) to build a time-frequency ratio/Wiener mask that attenuates frames and frequency bins where hi-hat, snare, or vocal bleed dominates the target stem.
2. **Segment Gating & HPSS:** Automatically discards windows flagged by `check-stems.py` (`dumped`, `energy-loss`, near-silent regions) and uses Harmonic-Percussive Source Separation (HPSS) plus light de-reverb when isolating sustained melodic/harmonic anchors.
3. **Anomaly & Outlier Rejection:** A lightweight Clean-Note Scorer (plus robust Median/MAD trimming across spectral flatness, inharmonicity, and timbre cluster distance) drops strummed-chord collisions and noisy bleed slices before anchor selection.

### Stage B — Core Voice-Config Student Model (~85–90% Weight)
- **Why not train an LLM to write `.sfz` or `.fxp` text?** Direct text generation of SFZ/FXP files is slow on 8 GB VRAM and prone to syntax errors, silent keys, and wrong octaves.
- **Frozen Encoder + Compact Config Head:** A frozen pretrained music encoder (**MERT** or **CLAP**, < 1 GB VRAM) extracts rich timbral/semantic audio embeddings from the cleaned stem. Combined with robust DSP stats (centroid, spectral tilt, ADSR, register, polyphony), a compact PyTorch Config Head (~5M–20M parameters) predicts a **bounded Voice Config JSON**:
  - **Engine selection:** `sfizz_sfz`, `vital_wavetable`, `surge_synth`, or `seed_library`.
  - **Sampling parameters:** anchor selection weights, harmonic-comb tightness, loop/crossfade windows, attack/release shaping.
  - **Tone & synth parameters:** 3-band Match EQ gains, filter cutoff & velocity tracking, amp/filter ADSR, wavetable/oscillator mix.
- **Deterministic Compilation:** Python scripts compile the validated JSON into `.sfz`, `.vital`, `.fxp`, and `.cantabileSong` files, guaranteeing zero syntax errors and zero silent keys.

### 1:1 Native Rendering (Fixing the Renderer Mismatch)
Earlier audition scripts used a custom Python WAV mixer because headless VST state-injection failed for `sfizz`. During training and evaluation, optimizing against a different renderer than Cantabile leads the model astray. Instead, candidate configs are rendered through **1:1 native engines** (`sfizz_render` CLI for `.sfz`, `surgepy` / native Vital rendering for synths) so what the Teacher and Student evaluate matches what plays on your ELB-02.

---

## 3. Teacher & Distillation Setup (Command Code GOAT + Local Ears)

### Verified Command Code API Capabilities
Probing `https://api.commandcode.ai/provider/v1` confirmed:
- `deepseek/deepseek-v4.1-flash` is available on `/chat/completions` (HTTP 200; outputs `reasoning_content`, so `max_tokens` needs sufficient headroom, e.g. `>= 512`).
- `Qwen/Qwen3.8-Omni-Flash` is listed, **rejects raw `input_audio` payloads (HTTP 400)** at the Command Code gateway, **but accepts `image_url` PNGs (HTTP 200)**.
- Generating a side-by-side diagnostic spectrogram PNG locally takes ~0.1–0.2 s warm (~87 KB), and a Command Code vision round-trip takes ~15–28 s (parallelizable across songs).

### Hybrid Teacher Loop (\$0 Extra API Cost)
To get both **real waveform fidelity** and **high-level perceptual critique** without extra API spend, the Teacher combines three components:

| Role | Engine / Model | What It Evaluates / Does | Speed |
| --- | --- | --- | --- |
| **Waveform Ears (Local)** | Frozen **CLAP / MERT** cosine similarity + Multi-Res STFT + DSP gates (`eval_tones.py`) | Catches what spectrograms miss: micro-pitch errors (±25¢), phase/comb artifacts, loop clicks, clipping, and raw timbral distance | < 50 ms on RTX 5070 |
| **Visual Critic (Command Code)** | `Qwen/Qwen3.8-Omni-Flash` (`image_url`) | Inspects a multi-panel diagnostic PNG (side-by-side Mel/CQT spectrogram, ADSR envelope, octave-band LTAS delta) → outputs structured critique + **blind, order-randomized A/B preference** | ~0.2 s PNG + ~15–28 s API |
| **Config Planner (Command Code)** | `deepseek/deepseek-v4.1-flash` | Reads Qwen's critique + DSP metrics + current config JSON → proposes bounded parameter diffs for the next iteration | Fast (text/JSON) |

> **Anti-Sycophancy Guard:** Qwen is never told which candidate is "v2" or "improved." Every A/B comparison randomizes top/bottom placement, and deterministic DSP gates (`eval_tones.py`) can never be overruled by a model vote. Each stem is capped at **3–4 refinement rounds**.

---

## 4. Two-Stage Training Roadmap

### Stage 1 — Automated Training on Online Songs

1. **Phase 1.0 — 1:1 Renderer & Stem Cleaner Setup**
   - Set up and verify `sfizz_render` CLI + `surgepy`/Vital native rendering.
   - Implement Stage A (cross-stem bleed mask, segment gating, HPSS, MAD outlier anchor rejection).
2. **Phase 1.1 — 5–10 Song Pilot (Go/No-Go Gate)**
   - Run the Hybrid Teacher Loop on 5–10 diverse songs and audition the resulting Cantabile setups live on the **ELB-02**.
   - **Goal:** Confirm the plugin/config space can actually produce faithful, musical voices before scaling up. If any instrument family hits a hard engine ceiling, add better free SFZ seeds or Vital wavetable extraction first.
3. **Phase 1.2 — Synthetic Ground-Truth Warm-Up (500–1,000 Examples)**
   - Locally render clean instrument tracks from randomized valid `sfizz` / `Vital` / `Surge` configs → mix with backing drums/bass → run BS-RoFormer to produce realistic separated stems.
   - Pretrain the Student Model on exact `(separated_stem → ground_truth_config)` pairs. This costs \$0 in API calls, has zero label noise, and trains in minutes on the RTX 5070.
4. **Phase 1.3 — Real-Song Teacher–Student Distillation (30–60 Songs)**
   - Download and separate 30–60 diverse real songs.
   - Run the Teacher Loop in parallel to collect winning Voice Config JSONs and `(winner, loser)` blind A/B preference pairs.
   - Fine-tune the Student Model with a hybrid objective combining:
     - **Supervised config loss** (matching Teacher-winning parameters),
     - **Preference / DPO ranking loss** (preferring Qwen A/B winners over losers), and
     - **Local perceptual reward** (CLAP/MERT similarity + DSP gate compliance).

### Stage 2 — Electone ELB-02 Human-in-the-Loop Fine-Tuning (RLHF / DPO)
Once Stage 1 produces a strong offline Student Model:
1. Run the Student Model on new songs and generate **two candidate Cantabile setups (A vs. B)** per keyboard.
2. Play them live on the **Yamaha ELB-02** through its real speakers / AUX IN.
3. Log quick human feedback: pick the A/B winner, or adjust 2–3 high-level controls (e.g., brightness, attack, low-end body) and save the preferred config.
4. Periodically run a fast (< 2 minutes on RTX 5070) **DPO / preference fine-tune** on the Student Model so it adapts to your real ear, playing dynamics, and Electone speaker acoustics.

---

## 5. Key Safeguards & Operational Notes

- **API Key Hygiene:** Store the Command Code API key in an environment variable (`COMMANDCODE_API_KEY`), never committed to code or config files. Rotate any key previously pasted in chat.
- **No Unbounded Loops:** Both Teacher and Student operate strictly within schema-validated JSON bounds and a 3–4 iteration cap, falling back cleanly to verified presets when needed.

---

## 6. Current Progress & Empirical Results (`deep_v5`)

### Completed Milestones (Stage 1: Phase 1.0 – Phase 1.3)
- **Phase 1.0–1.1 (1:1 Renderer, Cleaner & 8-Seed SFZ Library):** `sfizz_render.exe` 1:1 rendering, cross-stem bleed cleaning, 12-parameter bounded SFZ schema (`voice_config_schema.py`), polyphonic CQT transcription for chordal stems, and 8 registered CC0 seeds (`piano`, `electric_piano`, `acoustic_guitar`, `bass`, `violin`, `strings_ensemble`, `flute`, `saxophone`).
- **Phase 1.2 (Domain-Randomized Synthetic Pretraining):** Generated `1,120` domain-randomized samples (`140 × 8` seeds with `pedalboard.Reverb` + `Compressor`, polyphonic chords, and 10-song bleed pool). Pretrained `student_phase12.pt` achieved **`98.21%`** synthetic validation seed accuracy and **`65.1%`** zero-shot real seed accuracy on audited stems (up from `33.3%`).
- **Phase 1.3 (`deep_v5` Offline CLAP + Local DSP + Decoupled Distillation):**
  - Added offline `laion/clap-htsat-unfused` scoring (`scripts/clap_scorer.py`, cached under `workspace/cache/huggingface/`).
  - Created an audited 58-stem manifest (`verified_stem_seeds.json`) excluding 8 Demucs-bleed stems from training.
  - Upgraded `perceptual_eval.py` (MFCC 1..19, attack-time, HPSS HPR, lag-tolerant RMS, eval-only neutral reverb) and added 2-stage local DSP optimization in `teacher_loop.py` before LLM calls.
  - Collected **50 clean non-bleed trajectories** (`deep_v5`): **`36.0%`** convergence rate (vs. `1.7%` in `deep_v4`), **`0`** wrong-seed switches, and **`1,278,336`** tokens (~25.6k/stem, **3.7x** fewer tokens than `deep_v4`).
  - Distilled into `student_phase13.pt` with song-level 85/15 validation split, quality gating (`match >= 5.5`, `local >= 55`), and verified-only `seed_head` supervision (`post_real_val_param_mae_norm = 0.2356`, `final_acceptance.py` PASS).

### Next Up
- **Stage 2:** Live Yamaha ELB-02 auditioning and human-in-the-loop DPO fine-tuning (plus optional CLAP audio-to-audio fallback in `infer_student.py` for rare `other` stems).
- **VRAM & Disk Budget:** Freezing MERT/CLAP keeps GPU memory well under the 8 GB RTX 5070 ceiling during training, while 24-bit FLAC archival keeps per-song disk usage under the existing 1.2 GB budget.
