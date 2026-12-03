# electone-ai-tone-router

> 语言 / Language：[English](README.md)

给一个歌名（或链接），在你的 **雅马哈 ELB-02（STAGEA）** 上得到一套可演奏的配置。
项目会在本地 GPU 下载并分离混音、分析各声部的音乐角色与音色特征，并把三个键盘（右手 / 左手 / 脚键盘）映射到 Cantabile 里的 VST 音色——结合确定性 DSP/采样引擎与本地训练的 **AI 音色配置学生模型**（`deep_v5`）。

## 当前进度

| 阶段 | 状态 |
| --- | --- |
| 音频下载（曲名 → wav） | 已完成 |
| 轨道分离（6 轨，本地 GPU） | 已完成 |
| 分离失效检测与 24-bit FLAC 存储归档 | 已完成 |
| 二级鼓组细分（鼓 → 6 个部件） | 可选（`-RefineDrums`） |
| 实时进度显示 | 已完成 |
| 统一 MIR 分析与 Golden-Anchor / 采样 / 合成引擎 | 已完成 |
| 客观评估套件（6 项硬门，单曲 <1.2 GB） | 已完成 |
| 生成并自动导入 Cantabile（ELB-02）工程 | 已完成 |
| DSH 插件 `electone-tone-studio`（7 工具，38 项自检） | 已完成 |
| AI 音色配置学生模型（Phase 1.0–1.2，8 个 CC0 音色库 + 域随机化） | 已完成 |
| 教师–学生蒸馏训练（Phase 1.3 `deep_v5`：离线 CLAP + 本地 DSP + Qwen/DeepSeek） | 已完成 |
| Stage 2：ELB-02 实机听感反馈 DPO 微调 | 下一步 |

---

## 架构概览

在 6 轨分离前端之上，系统包含两层互补的音色构建管线：

1. **确定性 DSP 与 Cantabile 导出（`analyze_song.py` → `build_song_tone.py` → `eval_tones.py` → `build-cantabile.py`）**
   - **人声流行右手先验：** 在流行人声曲目（如《韦礼安 - 女孩》）中，人声承担主旋律且吉他轨含扫弦/串音残留，右手默认采用 **Accurate-Salamander** 音乐会三角钢琴（逐音真实采样 + 力度层 + 空气感高频搁架），左手负责区分音区的伴奏，脚键盘负责低音。
   - **硬件与路径保障：** 由于 `sforzando` 的 ARIA 引擎按 Windows 系统代码页解码 `.sfz` 路径，曲目目录使用确定性拼音 ASCII slug（`scripts/tone_paths.py`），键盘目录使用 `right` / `left` / `pedal`。三个键盘完整覆盖 ELB-02 物理音域（**49 / 49 / 20 键**，MIDI 通道 **1 / 2 / 3**），实测零死键。

2. **AI 音色配置学生模型（[student_model.py](scripts/student_model.py)）**
   - **8 个已注册 CC0 SFZ 种子音色库：** `piano`（Accurate-Salamander）、`electric_piano`（jRhodes3d）、`acoustic_guitar`（Karoryfer）、`bass`（Karoryfer）、`violin`（VSCO-2-CE）、`strings_ensemble`（VSCO-2-CE `ViolinEnsSusVib`）、`flute`（VSCO-2-CE）、`saxophone`（VCSL 次中音萨克斯）。
   - **12 参数有界 SFZ Schema（[voice_config_schema.py](scripts/voice_config_schema.py)）：** 预测低通（`cutoff_hz`、`fil_veltrack`）、高通（`hpf_hz`）、`amp_veltrack`、`ampeg_attack`、`ampeg_release` 与 3 段参量 EQ（`eq1/2/3_freq`、`eq1/2/3_db`），由 `tools/sfizz/sfizz_render.exe`（[native_render.py](scripts/native_render.py)）1:1 渲染，并对和弦类乐器启用多音高 CQT 扒谱。
   - **音色感知评估与离线 CLAP（[perceptual_eval.py](scripts/perceptual_eval.py)、[clap_scorer.py](scripts/clap_scorer.py)）：** 融合 LTAS/MR-STFT、MFCC 1..19 距离、起音时间差、HPSS 谐波比、带时移容差的包络相关、仅用于评估的中性 `pedalboard.Reverb`，以及本地离线 `laion/clap-htsat-unfused` 音频余弦相似度。（模型训练架构与 `deep_v5` 实测指标见 [model-building-plan.md](model-building-plan.md)。）

---

## 快速开始

```powershell
# 1) 下载 + 分离 + 24-bit FLAC 归档（单曲约 370 MB）
scripts\download-audio.ps1 "韦礼安 - 女孩"

# 2) 统一 MIR 分析
.venv\Scripts\python.exe scripts\analyze_song.py --song "韦礼安 - 女孩"

# 3) 生成三键盘 SFZ 音色
.venv\Scripts\python.exe scripts\build_song_tone.py --song "韦礼安 - 女孩" --sfz-only

# 4) 客观评估（6 项硬门 + 全阶段终验）
.venv\Scripts\python.exe scripts\eval_tones.py --song "韦礼安 - 女孩"
.venv\Scripts\python.exe scripts\final_acceptance.py

# 5) 导出并导入 Cantabile 工程
.venv\Scripts\python.exe scripts\build-cantabile.py --song "韦礼安 - 女孩" --verify
.venv\Scripts\python.exe scripts\import-cantabile.py --song "韦礼安 - 女孩"
```

---

## DSH 插件：`electone-tone-studio`

`electone-tone-studio` 将「分析 → 构建 → 评估 → 精修 → 导出」封装为 7 个 JSON 工具（`tone_inspect_song`、`tone_plan_registration`、`tone_build_anchor_sfz`、`tone_build_stem_synth`、`tone_render_and_eval`、`tone_refine_patch`、`tone_export_cantabile`），配合轻量 OSC 执行层 [surge-osc-plugin/README.md](surge-osc-plugin/README.md) 控制 Surge XT。

```powershell
node electone-tone-studio\test\selftest.mjs          # 离线自检 38 项
pnpm dsh plugin --profile web add .\electone-tone-studio
```

---

## 分离的局限

- **`other` 是残差桶，不是单一乐器**（`other = 混音 − (vocals + drums + bass + guitar + piano)`），使用前需结合起音、持续段、谱平坦度或 CLAP 相似度判断具体音色。
- **`piano` 可能为空，且 `guitar` 可能含串音**：Demucs 的准确率与曲目相关，钢琴成分可能落入 `other`，`guitar` 也可能混入钢琴/电钢/风琴残留。`scripts/check-stems.py` 会自动标出 `dumped`（`corr(other, mix) ≈ 1.0`）、`energy-loss` 与 `all-silent` 段落。
- **鼓组细分（`scripts/refine-stems.py`）：** 用 MDX23C DrumSep 拆分为 6 个部件（`kick` / `snare` / `toms` / `hh` / `ride` / `crash`），本机回退 CPU 运行，5 分钟曲目约 40 秒。

---

## 环境、安装与工作区

- **系统与硬件：** Windows 10/11（64 位）、Python 3.10+（已验证 3.14）、Git，推荐 NVIDIA GPU（CUDA；可用 `-Cpu` 回退）。
- **安装：** 运行 `.\scripts\setup-env.ps1` 创建 `.venv` 并安装 CUDA PyTorch 与 `bs-roformer-infer`（`audio-separator` 以 `--no-deps` 安装以防依赖冲突）。需自备 `yt-dlp.exe`、`ffmpeg.exe`、`ffprobe.exe` 放在 `tools/`，并将 `sfizz_render.exe` 放在 `tools/sfizz/`。
- **工作区隔离：** 所有下载、分离轨、模型权重、缓存与 AI 训练产物均通过 `scripts/_cache_env.py` 与 `scripts/common.ps1` 隔离在 `workspace/`（已加入 `.gitignore`）：
  - `workspace/audio/`、`workspace/stems/`、`workspace/analysis/`、`workspace/tone/`、`workspace/cantabile/`
  - `workspace/models/`（BS-RoFormer-SW 约 667 MB、MDX23C DrumSep 约 417 MB，首次运行自动下载）
  - `workspace/cache/`（PyTorch、Numba、pip 与 HuggingFace `laion/clap-htsat-unfused` 约 614 MB）
  - `workspace/libraries/`（CC0 SFZ 种子库）与 `workspace/ai_trainer/`（数据集、权重、轨迹、报告）

---

## 调用的开源资源

| 资源 | 用途 | 许可证 |
| --- | --- | --- |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | 音频下载 | Unlicense |
| [FFmpeg](https://ffmpeg.org/) | 音频转换 | LGPL/GPL |
| [PyTorch](https://pytorch.org/) / [transformers](https://github.com/huggingface/transformers) | 学生模型训练与离线 CLAP（`laion/clap-htsat-unfused`） | BSD-3 / Apache-2.0 |
| [librosa](https://librosa.org/) / [pedalboard](https://github.com/spotify/pedalboard) | 声学特征、CQT 扒谱、评估 DSP | ISC / GPLv3 |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) / [bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) | 6 轨分离 | MIT |
| [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | 可选鼓组二级细分 | MIT |
| [sfizz](https://github.com/sfztools/sfizz) | 1:1 SFZ 命令行渲染器（`sfizz_render.exe`） | BSD-2-Clause |
| [Surge XT](https://surge-synthesizer.github.io/) / [Cantabile](https://www.cantabilesoftware.com/) | 合成器 / VST 宿主 | GPLv3 / 商业软件 |

---

## 已知限制

- **本机无法在无头模式下注入 VST3 状态**（`pedalboard` 无头加载时 `sfizz` 只播放内置合成器、`sforzando` 渲染静音），因此 AI 管线改用 **`tools/sfizz/sfizz_render.exe` 原生 1:1 渲染**（`scripts/native_render.py`）。
- **`basic-pitch` 与 `pyworld` 暂无 Python 3.14 wheel**，已分别由轻量多音高 CQT 峰值检测 + `librosa.yin`（`scripts/voice_config_schema.py`）和正弦谐波+残余重合成（`scripts/anchor_resynth.py`）替代。
- **单曲推理中稀有 `other` 独奏轨的局限：** `distill_student.py` 的严格质量门控（`match >= 5.5`、`local >= 55`）保留了 28/50 条轨迹，`violin`/`flute` 的真实 `other` 样本仍偏少。下一步将在 `infer_student.py` 中加入 CLAP 音频相似度兜底，并推进 Stage 2 ELB-02 DPO 微调。
- **YouTube 人机校验：** 遇到拦截时可传 `-CookiesFromBrowser chrome` 复用浏览器会话；音频下载仅供个人学习使用。

---

## 脚本一览

| 脚本 | 用途 |
| --- | --- |
| `download-audio.ps1`、`separate-stems.ps1` | 下载音频、6 轨 GPU 分离、质量检测、24-bit FLAC 归档 |
| `check-stems.py`、`refine-stems.py`、`archive-stems.py`、`disk_budget.py` | 失效检测、鼓组细分、FLAC 压缩、`<1.2 GB` 预算检查 |
| `analyze_song.py`、`build_song_tone.py`、`eval_tones.py`、`final_acceptance.py` | 统一 MIR 前端、三键盘音色生成、6 项客观门、全阶段终验 |
| `build-cantabile.py`、`cantabile_format.py`、`import-cantabile.py` | Cantabile `.cantabileSong` 导出、状态序列化、自动导入 |
| `clap_scorer.py`、`audio_features.py`、`perceptual_eval.py`、`stem_cleaner.py` | 离线 CLAP 打分、84 维特征提取、音色感知评估、串音清理 |
| `voice_config_schema.py`、`native_render.py`、`student_model.py`、`infer_student.py` | 12 参数 SFZ 编译 + CQT 扒谱、`sfizz_render.exe` 封装、学生模型与单曲推理 |
| `_cache_env.py`、`common.ps1`、`progress.py`、`setup-env.ps1`、`tone_paths.py` | 工作区/缓存隔离、进度条、环境安装、ASCII 路径 slug |

---

## 后续计划

- **Stage 2：** 在雅马哈 ELB-02 实机试听并进行人机协同 DPO 微调。
- **单曲 `other` 轨兜底：** 在 `infer_student.py` 中为稀有独奏 `other` 轨加入 CLAP 音频相似度选种。
- **可选扩展 CC0 种子库：** 补充 `electric_guitar`、`trumpet`、`organ` SFZ 种子。
- **分离失效段落修复：** 自动修复或替换 `dumped` / `energy-loss` 片段。

## 相关文档

- [model-building-plan.md](model-building-plan.md) —— AI 音色配置训练架构与 `deep_v5` 实测结果
- [prerequisites_zh.md](prerequisites_zh.md) / [prerequisites.md](prerequisites.md) —— ELB-02 硬件、Cantabile 与 AI 前置条件
