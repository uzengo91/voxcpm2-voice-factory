# VoxCPM2 声音复刻与 48kHz 长篇口播生产管线

本目录沉淀了经过实战验证的 **OpenBMB/VoxCPM2 (`openbmb/VoxCPM2`, 2.29B, 原生 48kHz AudioVAE V2)** 双轨声音复刻方案：

- **轨道 A · LoRA 轻量微调**：5–10 分钟干净人声 + **Colab L4 (24GB)**，10–14 分钟出模，每人仅 `~150–250 MB` 适配器，适合多主播矩阵与快速复刻。
- **轨道 B · Full SFT 全参微调**：30–60 分钟多集语料 + **Colab A100 (80GB / 40GB)**，12–30 分钟出模，导出纯净 `4.62 GB` 独立 `bf16` 推理模型，音色/高频空气感/长篇稳定性达到准真人天花板。

两套轨道共用同一套 **48kHz 音频精洗标准、口播文本规范化器、Whisper CER + WavLM-SV 闭环质检** 以及 **统一生产推理入口 `infer_voxcpm2.py`**。

---

## 1. LoRA vs Full SFT 选型决策表

| 维度 | 轨道 A：LoRA（轻量多主播） | 轨道 B：Full SFT（旗舰 IP 全参） |
| :--- | :--- | :--- |
| **干净人声需求** | **5–10 分钟**（约 35–60 条精洗句） | **30–60 分钟**（推荐清洗后 30–38 分钟 / 160–210 条） |
| **推荐显卡** | Colab **L4 (24GB)**（或 T4 降配） | Colab **A100 80GB**（首选）或 **A100 40GB**（需 `--use-8bit-adam`） |
| **训练峰值显存** | `16.9–19.9 GB`（`bs=1 × accum=4`） | `65.28 GB`（80G `bs=4×4` FP32 fused AdamW）<br>`~30–34 GB`（40G `bs=2×8` `--use-8bit-adam`） |
| **训练耗时（不含去 BGM）** | `10.7–14.1 min / 人`（100 steps） | `12.7 min`（A100 80G，350 steps）<br>`~25–35 min`（A100 40G 8bit Adam） |
| **GPU 去 BGM 速度** | 可选（若源素材已去 BGM 则免） | A100 Demucs `htdemucs_ft` 约 **11.8x 实时**（60 分钟原片 ≈ 5 分钟） |
| **模型产物大小** | `~150–250 MB / 人`（共用 1 份 4.6GB 底座热切换） | **`4.62 GB`** 独立纯净 `model_bf16/`（已剔除 16GB `optimizer.pth`） |
| **推理速度（RTF，越小越快）** | `1.46–1.50`（含 LoRA 旁路开销） | **`1.14`**（无旁路开销，**快 24%**） |
| **推理是否需参考音** | **必须**固定 1 条 9–12s 参考音（`lora_ref` / `lora_ultimate`）；默认跳过 `pure_lora` | **必须**固定 1 条 9–12s 参考音（`full_sft_ultimate` 达天花板：**`cos 0.9922`**, F0 偏差 `0.08st`, 高频误差 `+0.09/-0.41 dB`, 长篇 F0 std `6.32Hz`）；**默认跳过 `full_sft_pure`**（30–60 分钟盲读易基频/语速漂移） |
| **典型适用场景** | 批量复刻多位主播、素材少（<15 分钟）、低成本试水、多音色单卡热切换 | 核心主力 IP、高频长篇口播量产、追求 10–18kHz 棚录空气感与跨段极致稳定 |

---

## 2. 脚本与模块清单

| 文件 | 角色 | 说明 |
| :--- | :--- | :--- |
| [`infer_voxcpm2.py`](./infer_voxcpm2.py) | **生产推理（双轨统一）** | 一键加载 Full SFT `model_bf16/` 或 底座+LoRA，支持单句 `--text` / 长篇 `--script`、`auto/pure/ref/ultimate`、自动句首回退、可选 ASR/SV 质检与 SRT 导出 |
| [`oral_text_normalizer.py`](./oral_text_normalizer.py) | 文本前处理 | 全角中文标点统一、数字/年份/百分比口语化、专有名词读音词典、50–105 字自然段落规划 |
| [`voxcpm2_eval_utils.py`](./voxcpm2_eval_utils.py) | 评测与母带拼接 | `SpeakerVerifier` (WavLM-SV)、`BackAsrVerifier` (Whisper-large-v3-turbo)、F0/断音检测、48kHz 原声底噪无缝母带拼接 |
| [`curate_voxcpm2_dataset.py`](./curate_voxcpm2_dataset.py) | **轨道 A 语料精洗** | 单/多说话人 5–10 分钟干净音频 → Whisper 标点切片 + 自动 F0 音区聚类 + 9–12s 参考音 + 房间底噪 |
| [`run_voxcpm2_zero_shot.py`](./run_voxcpm2_zero_shot.py) | 零样本基线（可选） | 在底座上跑 Zero-Shot Ultimate Cloning 作为 Before 对比基线 |
| [`train_voxcpm2_lora.py`](./train_voxcpm2_lora.py) | **轨道 A 训练** | L4 安全显存 LoRA 编排（调用官方 `train_voxcpm_finetune.py`），自动选最佳验证步到 `best_val/` 并清理优化器垃圾 |
| [`eval_voxcpm2_lora.py`](./eval_voxcpm2_lora.py) | 轨道 A 评测 | 默认只对比 `lora_ref` / `lora_ultimate`（跳过 `pure_lora`，可加 `--include-pure` 调试）并产出 `voxcpm2_summary.json` |
| [`longform_voxcpm2_tts.py`](./longform_voxcpm2_tts.py) | 轨道 A 批量长篇 | 按 `voxcpm2_summary.json` 胜出模式批量跑 48kHz 长篇（内置 CER≤6% 重试与 `lora_ref` 句首回退） |
| [`prepare_full_sft_corpus.py`](./prepare_full_sft_corpus.py) | **轨道 B 多集精洗** | GPU Demucs `htdemucs_ft` 去 BGM + 65Hz 高通 + 线性 -18 LUFS 48kHz + Whisper 标点切分 + WavLM-SV 跨集提纯 + 分层验证集 |
| [`train_voxcpm2_full_sft.py`](./train_voxcpm2_full_sft.py) | **轨道 B 训练** | 2.29B 全参微调（冻结 AudioVAE），RAM 预加载 16kHz 波形，确定性 2-pass `fork_rng` 验证 + 早停 + 纯净 `model_bf16/` 导出，支持 `--use-8bit-adam` |
| [`eval_and_longform_full_sft.py`](./eval_and_longform_full_sft.py) | 轨道 B 评测 | 默认对比 `full_sft_ref` / `full_sft_ultimate` 短篇 + 生成 1 条最优带参考音 48kHz 长篇（跳过 `full_sft_pure` 省 35%–50% 算力；调试可传 `--include-pure`） |

---

## 3. Colab / Linux GPU 环境初始化

> **重要**：在海外 Colab 机器上统一走 **HuggingFace Hub**，不要走 ModelScope（会被限速至 ~22 kB/s）；同时不要安装 `faster-whisper`/`ctranslate2`（在 CUDA 13 环境下会报 `libcublas.so.12` 与 PyAV 冲突），全部使用原生 PyTorch `transformers` `bf16 + sdpa`。

```bash
# 1. 基础依赖（PyTorch 已预装于 Colab）
pip install -q --upgrade transformers safetensors soundfile librosa pyloudnorm pyyaml huggingface_hub hf_transfer

# 2. 轨道 B 需要 GPU Demucs 去 BGM 时安装（轨道 A 如素材已干净可跳过）
pip install -q demucs

# 3. 仅在 A100 40GB 跑 Full SFT (--use-8bit-adam) 时安装
# pip install -q bitsandbytes

# 4. 拉取 OpenBMB/VoxCPM 源码与 openbmb/VoxCPM2 底座权重
export HF_HUB_ENABLE_HF_TRANSFER=1
git clone --depth 1 https://github.com/OpenBMB/VoxCPM.git /content/VoxCPM
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("openbmb/VoxCPM2", local_dir="/content/models/VoxCPM2")
'
```

---

## 4. 轨道 A：LoRA 快速复刻全流程（L4 · 5–10 分钟语料）

假设要复刻一位新说话人 `<speaker>`（例如 `speaker_a`），手头有一段 5–10 分钟的干净单人棚录音频 `/content/raw/speaker_a.wav`（若带 BGM，先用轨道 B 的 `prepare_full_sft_corpus.py --raw-extra-dir ...` 或 Demucs 分离出人声）。

### Step A1：48kHz 精洗与自动音区聚类

```bash
python3 curate_voxcpm2_dataset.py \
  --input-audio /content/raw/speaker_a.wav \
  --speakers speaker_a \
  --gender auto \
  --output-root /content/work/curated \
  --val-count 4
```
- 产出 `/content/work/curated/speaker_a/`：`train.jsonl`、`val.jsonl`、`speaker_a_ref.wav`（自动精选 9–12s 最佳参考音）、`ref_text.txt`、`room_tone_48k.wav`、`curation_report.json`。
- `--gender` 支持 `auto`（自动聚类主音区 ±4.5 半音）、`male`（85–195 Hz）、`female`（145–290 Hz），也可用 `--min-f0-hz / --max-f0-hz / --target-f0-hz` 手动覆盖。

### Step A2：L4 LoRA 微调（10–14 分钟）

```bash
python3 train_voxcpm2_lora.py \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --curated-root /content/work/curated \
  --lora-root /content/work/lora \
  --speakers speaker_a \
  --batch-size 1 --grad-accum-steps 4 \
  --num-iters 100 --valid-interval 10 --save-interval 10 \
  --learning-rate 1e-4 --warmup-steps 15 \
  --lora-r 32 --lora-alpha 32 --lora-dropout 0.05
```
- 产物：`/content/work/lora/speaker_a/checkpoints/best_val/`（仅 ~150–250 MB，自动按验证集 loss 挑选最优步并剔除优化器文件）。

### Step A3（可选）：Before/After 评测与模式优选

```bash
# 零样本基线
python3 run_voxcpm2_zero_shot.py \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --curated-root /content/work/curated \
  --test-prompts /content/work/test_prompts.json \
  --output-dir /content/work/eval \
  --speakers speaker_a

# 参考音模式对比 (lora_ref vs lora_ultimate；默认跳过 pure_lora，调试可加 --include-pure)
python3 eval_voxcpm2_lora.py \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --curated-root /content/work/curated \
  --lora-root /content/work/lora \
  --test-prompts /content/work/test_prompts.json \
  --output-dir /content/work/eval \
  --speakers speaker_a
```

### Step A4：打包回传本机
只需保留并下载 4 个轻量资产（总计 ~200 MB）：
1. `lora/<speaker>/checkpoints/best_val/`（含 `lora_config.json` + `lora_weights.safetensors`）
2. `curated/<speaker>/<speaker>_ref.wav` 与 `ref_text.txt`
3. `curated/<speaker>/room_tone_48k.wav`
4. `curated/<speaker>/curation_report.json`

---

## 5. 轨道 B：Full SFT 旗舰复刻全流程（A100 · 30–60 分钟语料）

### 素材采集规范
- **推荐原始素材**：同一主播 **4–6 集单人室内棚录口播**，总计 **45–60 分钟**（经去 BGM + 标点切分 + 音区/SNR/声纹提纯后，自然落在 **30–38 分钟** 黄金训练区间）。
- **务必避开**：双人访谈/播客串台、户外手持风噪、强烈混响现场、大段他人原声剪辑。
- **单人下载示例**：`yt-dlp -f "bestaudio" --extract-audio --audio-format opus ...`（优先无损或 128–160 kbps Opus/M4A）。

### Step B1：多集 GPU 去 BGM + 48kHz 跨集精洗

```bash
python3 prepare_full_sft_corpus.py \
  --speaker speaker_a \
  --raw-extra-dir /content/work/raw_episodes \
  --clean-vocals-dir /content/work/clean_vocals_48k \
  --output-dir /content/work/curated_full_sft \
  --gender auto \
  --demucs-model htdemucs_ft --demucs-shifts 1 \
  --val-count 8 --min-sv-cos 0.88 --max-kept-minutes 40.0
```
- 如果你手头已有一段高纯度基准人声（如 10 分钟棚录无 BGM 音频），可额外传入 `--existing-clean /content/work/base_clean.flac` 作为 WavLM-SV 声纹锚点与房间底噪来源；不传则自动取全部音轨中 Top-20 高 SNR 片段构建锚点。
- 支持断点缓存：已分离的 `clean_vocals_48k/*.wav` 和已转写的 `asr_cache/*.sentences.json` 会自动复用。

### Step B2：A100 全参微调并导出纯净 `model_bf16/`

**A100 80GB（推荐，~12.7 分钟，峰值 ~65.3 GB）：**
```bash
python3 train_voxcpm2_full_sft.py \
  --speaker speaker_a \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --train-manifest /content/work/curated_full_sft/train.jsonl \
  --val-manifest /content/work/curated_full_sft/val.jsonl \
  --output-dir /content/work/full_sft_out \
  --batch-size 4 --grad-accum-steps 4 \
  --learning-rate 1e-5 --max-steps 350 --warmup-ratio 0.10 \
  --valid-interval 25 --early-stop-rises 3
```

**A100 40GB（需启用 8-bit AdamW，~25–35 分钟，峰值 ~30–34 GB）：**
```bash
python3 train_voxcpm2_full_sft.py \
  --speaker speaker_a \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --train-manifest /content/work/curated_full_sft/train.jsonl \
  --val-manifest /content/work/curated_full_sft/val.jsonl \
  --output-dir /content/work/full_sft_out \
  --batch-size 2 --grad-accum-steps 8 --use-8bit-adam \
  --learning-rate 1e-5 --max-steps 350 --warmup-ratio 0.10 \
  --valid-interval 25 --early-stop-rises 3
```
- 产物：`/content/work/full_sft_out/model_bf16/`（精确 **4.62 GB**，内含 `model.safetensors` ~4.27 GB + `audiovae.pth` 0.35 GB + `config.json` + tokenizer，零 `optimizer.pth` 垃圾）。

### Step B3：参考音模式短篇优选 + 最优 48kHz 长篇闭环评测（默认跳过 `pure`）

```bash
python3 eval_and_longform_full_sft.py \
  --speaker speaker_a \
  --voxcpm-repo /content/VoxCPM \
  --model-bf16-dir /content/work/full_sft_out/model_bf16 \
  --curated-dir /content/work/curated_full_sft \
  --train-report /content/work/full_sft_out/full_sft_train_report.json \
  --test-prompts /content/work/test_prompts.json \
  --longform-script /content/work/speaker_a_longform.txt \
  --output-dir /content/work/full_sft_eval
```
- 默认只测 `full_sft_ref` 与 `full_sft_ultimate`，长篇也只产出胜出的 1 条带参考音版本（`*_best.wav`），直接省下约 35%–50% 评测时间；仅在科研消融对比时附加 `--include-pure`。

---

## 6. 生产推理指南（`infer_voxcpm2.py`）

### 推理模式选择建议

| 模式 | 适用模型 | 特点与建议 |
| :--- | :--- | :--- |
| **`auto`（默认推荐）** | Full SFT / LoRA | **强制要求 `--ref-wav`**；同时提供 `--ref-text` 时默认走 `ultimate`，开启 `--enable-asr-qa` 后若某段句首续写吞字导致 CER 超限，自动无缝回退 `ref` 模式兜底；仅给 `--ref-wav` 则直接走 `ref`。 |
| **`ultimate`** | Full SFT / LoRA | 传入 `prompt_wav + prompt_text + reference_wav`，音色相似度、基频锁定和 10–18kHz 空气感最高。 |
| **`ref`** | Full SFT / LoRA | 仅传 `reference_wav_path`（结构隔离），不续写参考句尾韵，适合参考音句尾平降（如偏低沉平降收尾的语调）或容易句首吞字的开场白。 |
| **`pure`（仅限调试）** | **生产跳过** | 完全免参考音盲读。在 LoRA 及 30–60 分钟 Full SFT 下均易出现基频漂移（+1.5 半音以上）与跨段音色摇摆，评测脚本已默认跳过，仅在显式传 `--mode pure` / `--include-pure` 时启用。 |

### 示例 1：使用已训练的 Full SFT 模型生成 48kHz 长篇口播（带双闭环质检）

```bash
python3 infer_voxcpm2.py \
  --voxcpm-repo /content/VoxCPM \
  --model-dir /path/to/tts/voxcpm2_speaker_a_full_sft/model_bf16 \
  --mode auto \
  --ref-wav /path/to/tts/voxcpm2_speaker_a_full_sft/refs/speaker_a_full_sft_ref.wav \
  --ref-text-file /path/to/ref_text.txt \
  --room-tone /path/to/room_tone_48k.wav \
  --script /path/to/my_article.txt \
  --enable-asr-qa --enable-sv-qa --best-of 3 --max-cer 0.06 \
  --output /path/to/out/speaker_a_episode01.wav
```
自动输出：
- `speaker_a_episode01.wav`（48kHz mono PCM_16 广播级母带）
- `speaker_a_episode01.srt`（精确段落时间轴字幕）
- `speaker_a_episode01_qa.json`（每段 CER / WavLM 余弦 / F0 / RTF 完整审计日志）

### 示例 2：Full SFT + 结构隔离 `ref` 快速单句直出（无需传 `--ref-text`）

```bash
python3 infer_voxcpm2.py \
  --voxcpm-repo /content/VoxCPM \
  --model-dir /path/to/tts/voxcpm2_speaker_a_full_sft/model_bf16 \
  --mode ref \
  --ref-wav /path/to/tts/voxcpm2_speaker_a_full_sft/refs/speaker_a_full_sft_ref.wav \
  --text "哈喽大家好，欢迎收听本期节目！今天咱们用五分钟把这项工程实践的底层逻辑彻底聊透。" \
  --output /path/to/out/intro.wav
```

### 示例 3：底座 + LoRA 热加载推理

```bash
python3 infer_voxcpm2.py \
  --voxcpm-repo /content/VoxCPM \
  --model-dir /content/models/VoxCPM2 \
  --lora-dir /path/to/lora/speaker_a/checkpoints/best_val \
  --mode auto \
  --ref-wav /path/to/curated/speaker_a/speaker_a_ref.wav \
  --ref-text-file /path/to/curated/speaker_a/ref_text.txt \
  --script /path/to/my_article.txt \
  --enable-asr-qa \
  --output /path/to/out/speaker_a_ep01.wav
```

### 示例 4：自定义专有名词读音词典（`--lexicon-json`）
创建 `lexicon.json`（会与 `oral_text_normalizer.py` 内置词典合并）：
```json
{
  "MyBrand": "我的品牌",
  "Qwen3": "千问三",
  "DeepSeek": "Deep Seek",
  "CUDA": "库达"
}
```

---

## 7. 实战避坑清单（必须遵守）

1. **禁止在海外 Colab 走 ModelScope 下载模型**：ModelScope 会限速至 ~22 kB/s（11 小时 ETA）。统一使用 HuggingFace Hub（`openbmb/VoxCPM2`、`openai/whisper-large-v3`、`openai/whisper-large-v3-turbo`、`microsoft/wavlm-base-plus-sv`），配合 `HF_HUB_ENABLE_HF_TRANSFER=1` 可达 200–400 MB/s。
2. **禁止在 Colab CUDA 13 (`cu130`) 上用 `faster-whisper`/`ctranslate2`**：会报 `libcublas.so.12 not found` 及 PyAV `metadata_errors` 崩溃。一律用原生 PyTorch `transformers` + `dtype=torch.bfloat16` + `attn_implementation="sdpa"`。
3. **`transformers 5.x` `batch_decode(..., output_offsets=True)` 返回空 offsets**：已在本管线中统一改为单条 `processor.decode(pred_ids[0], skip_special_tokens=True, output_offsets=True)`。
4. **Whisper 反向质检遇到 TTS 未吐 EOS（>30s 音频）会崩溃**：`BackAsrVerifier` 已强制按 28s 分块解码，并在推理端开启 `retry_badcase=True` 与 `max_len=2048`。
5. **VoxCPM2 官方训练脚本依赖 `datasets/torchcodec` 易冲突且磁盘 I/O 卡顿**：`train_voxcpm2_full_sft.py` 直接将全部 16kHz 波形预加载进 RAM，并复用官方 `HFVoxCPMDataset.collate_fn` + `BatchProcessor`。
6. **严防 Full SFT 产物磁盘膨胀（32GB → 4.62GB）**：官方 `save_checkpoint` 默认存 FP32（8.2GB）+ `optimizer.pth`（16GB）+ `latest/` 重复副本。`train_voxcpm2_full_sft.py` 导出时显式转为 `torch.bfloat16` 并仅保留推理必需文件（`4.62 GB`）。
7. **`ultimate` 模式句首吞字防护**：极少数段落续写边界可能吃掉开场词（如“哈喽”“那”）。长篇生产时务必在 `infer_voxcpm2.py` 使用 `--mode auto --enable-asr-qa`，超限时会自动回退 `ref` 模式治愈。
8. **严禁对人声语料做激进动态压缩或暴力降噪**：会抹平唇齿细节与 10–18kHz 空气感。语料预处理仅做 **65Hz 2阶高通 + 纯线性 -18 LUFS 响度对齐 + -1.0 dBFS 线性峰值保护**，长篇段间仅做 ±4 dB 线性电平微调。
9. **生产与常规评测一律跳过 `pure`（免参考音盲读）**：在 5–60 分钟语料规模下，无论 LoRA 还是 Full SFT，2.29B 底座的通用预训练先验仍强于单人增量更新，不传参考音盲读会导致基频漂移（+1.5 半音以上）、语速变慢及跨段音色摇摆。生产和常规评测一律绑定 1 条自动精选的 9–12s 固定参考音（`ultimate` / `ref`），仅科研消融时再手动加 `--include-pure`。
10. **Colab 算力释放规范**：训练与评测完成后务必将 `model_bf16/`（或 `best_val/`）、`refs/`、`room_tone_48k.wav` 及评测音频同步回本机并做 SHA256 校验，随后立即释放 Colab GPU 避免白烧 CU。
