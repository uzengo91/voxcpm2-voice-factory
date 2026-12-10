---
name: voxcpm2-voice-factory
description: End-to-end OpenBMB/VoxCPM2 (2.29B, native 48kHz) voice post-training (LoRA on Colab L4 or Full SFT on Colab A100) and long-form oral speech synthesis skill. Trigger whenever the user asks to fine-tune or clone a consented speaker's voice with VoxCPM2 (声音微调、声音模型后训练、复刻口播音色), choose between LoRA and Full SFT on Google Colab GPUs (e.g., Google AI Ultra 20x / Colab Pro+ CU), harvest and Demucs-clean multi-episode speech corpora, or run 48kHz long-form synthesis with Whisper CER + WavLM-SV QA.
---

# VoxCPM2 Voice Factory (LoRA + Full SFT)

Production workflow for post-training **OpenBMB/VoxCPM2 (`openbmb/VoxCPM2`, 2.29B, native 48 kHz AudioVAE V2)** on Google Colab GPUs (such as **Google AI Ultra 20x / Colab Pro+ Compute Units** provisioning L4 24GB or A100 40GB/80GB) or any CUDA Linux GPU, producing broadcast-grade 48 kHz long-form oral narration.

All reusable scripts live in `scripts/` alongside this `SKILL.md`. Read [`scripts/README.md`](scripts/README.md) for full CLI flags and copy-paste command templates.

> **Consent & Ethics**: Only train or synthesize voices that belong to you or for which you have explicit permission from the speaker.

---

## Step 0: Track Selection & GPU Budget Confirmation

Before allocating any GPU or starting training, confirm the target track and compute budget with the user:

| Track | Clean Speech Needed | Recommended GPU | Train Time | Artifact Size | Inference Speed (RTF) | Ref Audio Requirement | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Track A · LoRA** | 5–10 min | Colab **L4 (24GB)** | 10–14 min | ~150–250 MB / speaker | ~1.46–1.50 | **Required** (1 fixed 9–12s ref WAV) | Multi-speaker roster, low CU budget, <15 min footage |
| **Track B · Full SFT** | 30–60 min (curate to 30–38 min) | Colab **A100 80GB** (preferred) or **A100 40GB** (`--use-8bit-adam`) | 12–18 min (80G) / 25–35 min (40G) | **4.62 GB** standalone `model_bf16/` | **1.14** (24% faster) | **Required** (1 fixed 9–12s ref WAV; `ultimate` achieves cos ~0.99, F0 dev <0.1st, HF err <0.5 dB; **skip `pure`**) | Flagship IP, heavy long-form production, studio-grade 10–18kHz air |
| **Track C · Production Inference** | Existing saved model | Colab L4 / T4 (5.9 GB VRAM) | N/A | N/A | 1.14–1.50 | Per model track | Generating new episodes with a trained speaker |

---

## Step 1: Provision a Colab / CUDA GPU Runtime

1. Provision a GPU runtime sized to the chosen track (for example using **Google AI Ultra 20x / Colab Pro+ Compute Units** via Google Colab UI, Colab CLI, or any installed Colab automation plugin):
   - **Track A (LoRA)**: L4 24GB (peak ~17–20 GB VRAM).
   - **Track B (Full SFT)**: A100 80GB (peak ~65.3 GB VRAM, ~12.7 min) or A100 40GB with `--use-8bit-adam` (peak ~30–34 GB VRAM, ~25–35 min).
2. Upload the bundled `scripts/` directory to `/content/voxcpm2_pipeline/` on the worker (or run directly on a local CUDA machine).
3. Always release / disconnect the Colab runtime as soon as artifacts are downloaded and verified to avoid idle CU burn.

---

## Step 2: Worker Environment Bootstrap

Install CUDA-13-safe packages and download models from **HuggingFace Hub** (avoid ModelScope on overseas Colab runtimes):

```bash
pip install -q --upgrade transformers safetensors soundfile librosa pyloudnorm pyyaml huggingface_hub hf_transfer
# Track B vocal separation:
pip install -q demucs
# Only for A100 40GB Full SFT (--use-8bit-adam):
# pip install -q bitsandbytes

export HF_HUB_ENABLE_HF_TRANSFER=1
git clone --depth 1 https://github.com/OpenBMB/VoxCPM.git /content/VoxCPM
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("openbmb/VoxCPM2", local_dir="/content/models/VoxCPM2")'
```

---

## Step 3: Corpus Harvesting & 48 kHz Curation

### Source Audio Standards
- Prefer **solo indoor studio talking-head recordings**; exclude multi-person interviews, outdoor wind noise, heavy reverb, and third-party voice clips.
- Never apply aggressive dynamic compression or harsh denoise; preserve 10–18 kHz condenser-mic air. All pipeline scripts apply only **65 Hz 2nd-order HPF + linear -18 LUFS normalization + -1.0 dBFS linear peak guard**.

### Track A (LoRA · 5–10 min)
If the source has BGM, run Demucs separation first (`scripts/prepare_full_sft_corpus.py` or Demucs CLI); once vocals are clean, run:

```bash
python3 scripts/curate_voxcpm2_dataset.py \
  --input-audio /content/raw/<speaker>.wav \
  --speakers <speaker> --gender auto \
  --output-root /content/work/curated --val-count 4
```
- Auto-detects the speaker's median F0 and tightens pitch bounds (`±4.5 st`) unless overridden with `--gender male|female` or `--min-f0-hz / --max-f0-hz / --target-f0-hz`.

### Track B (Full SFT · 30–60 min raw → 30–38 min curated)
Collect 4–6 solo episodes (~45–60 min raw), upload to `/content/work/raw_episodes/`, and run GPU Demucs `htdemucs_ft` (~11.8x realtime on A100) + Whisper-large-v3 punctuated slicing + WavLM-SV cross-episode filtering:

```bash
python3 scripts/prepare_full_sft_corpus.py \
  --speaker <speaker> \
  --raw-extra-dir /content/work/raw_episodes \
  --clean-vocals-dir /content/work/clean_vocals_48k \
  --output-dir /content/work/curated_full_sft \
  --gender auto --demucs-model htdemucs_ft --demucs-shifts 1 \
  --val-count 8 --min-sv-cos 0.88 --max-kept-minutes 40.0
```
- Optionally pass `--existing-clean /path/to/clean_base.flac` as a studio WavLM-SV anchor; if omitted, the script builds a self-centroid from the top-20 highest-SNR clips.

---

## Step 4: Training & Clean Artifact Export

### Track A: LoRA on L4 (24 GB)
```bash
python3 scripts/train_voxcpm2_lora.py \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --curated-root /content/work/curated \
  --lora-root /content/work/lora \
  --speakers <speaker> \
  --batch-size 1 --grad-accum-steps 4 \
  --num-iters 100 --valid-interval 10 --save-interval 10 \
  --learning-rate 1e-4 --warmup-steps 15 \
  --lora-r 32 --lora-alpha 32 --lora-dropout 0.05
```
- Exports `checkpoints/best_val/` (~150–250 MB) with optimizer files pruned.

### Track B: Full SFT on A100
- **A100 80GB** (~65.3 GB VRAM, ~12.7 min): `--batch-size 4 --grad-accum-steps 4` (fused FP32 AdamW).
- **A100 40GB** (~32 GB VRAM, ~25–35 min): `--batch-size 2 --grad-accum-steps 8 --use-8bit-adam`.

```bash
python3 scripts/train_voxcpm2_full_sft.py \
  --speaker <speaker> \
  --voxcpm-repo /content/VoxCPM \
  --pretrained-dir /content/models/VoxCPM2 \
  --train-manifest /content/work/curated_full_sft/train.jsonl \
  --val-manifest /content/work/curated_full_sft/val.jsonl \
  --output-dir /content/work/full_sft_out \
  --batch-size 4 --grad-accum-steps 4 \
  --learning-rate 1e-5 --max-steps 350 --warmup-ratio 0.10 \
  --valid-interval 25 --early-stop-rises 3
```
- Exports standalone **`model_bf16/` (~4.62 GB)** (`model.safetensors` cast to `bf16` + `audiovae.pth` + configs/tokenizer; zero 16 GB `optimizer.pth` or `latest/` bloat).

---

## Step 5: Evaluation & Unified Production Inference

- **Benchmarking a newly trained speaker (skip `pure` by default)**:
  - LoRA: `scripts/run_voxcpm2_zero_shot.py` → `scripts/eval_voxcpm2_lora.py` (tests `lora_ref` vs `lora_ultimate`, skipping `pure_lora` by default) → `scripts/longform_voxcpm2_tts.py`.
  - Full SFT: `scripts/eval_and_longform_full_sft.py` (tests `full_sft_ref` vs `full_sft_ultimate` + generates **only 1** winning reference-guided long-form master, skipping `full_sft_pure` by default to save 35–50% eval GPU time; pass `--include-pure` only for explicit zero-ref ablation).
- **Production synthesis (any Full SFT or LoRA speaker)**:
  Use `scripts/infer_voxcpm2.py`:
  - Pass `--model-dir <model_bf16>` for Full SFT, or `--model-dir <base> --lora-dir <best_val>` for LoRA.
  - Default `--mode auto` **requires `--ref-wav`** (9–12s fixed reference WAV); with `--ref-text-file` + `--enable-asr-qa --enable-sv-qa` it runs `ultimate` mode with Best-of-3, CER ≤ 6% retry gate, and automatic `ref` fallback if continuation onset clipping occurs.
  - Use `--lexicon-json` for speaker-specific brand/English pronunciation overrides (e.g. `{"MyBrand": "我的品牌"}`).

---

## Step 6: Artifact Verification & GPU Release

1. Download clean artifacts to `./outputs/voxcpm2_<speaker>_<lora|full_sft>/`:
   - Model (`best_val/` for LoRA, or `model_bf16/` for Full SFT)
   - Fixed reference audio (`<speaker>_ref.wav` + `ref_text.txt`) and `room_tone_48k.wav`
   - Evaluation WAVs, SRT, and JSON QA reports
2. Verify **SHA256 checksums** of large model weights (`model.safetensors`, `audiovae.pth`, `lora_weights.safetensors`) between Colab and local storage.
3. Verify output audio locally with `ffprobe` / `ffmpeg` (sample rate 48 kHz, zero clipping, no dead silence) and inspect Whisper CER + WavLM-SV metrics.
4. Immediately shut down / release the Colab runtime to stop CU billing.

---

## Non-Negotiable Engineering Guardrails

1. **No ModelScope on overseas Colab**: always use HuggingFace Hub (`openbmb/VoxCPM2`, `openai/whisper-large-v3`, `openai/whisper-large-v3-turbo`, `microsoft/wavlm-base-plus-sv`).
2. **No `faster-whisper` / `ctranslate2` on Colab CUDA 13**: always use PyTorch `transformers` (`bf16 + sdpa`).
3. **`transformers 5.x` offset decoding**: always call single-sequence `processor.decode(pred_ids[0], skip_special_tokens=True, output_offsets=True)` (handled in `scripts/`).
4. **Whisper >30s runaway protection**: `BackAsrVerifier` chunks audio at 28s windows and synthesis enforces `retry_badcase=True`, `max_len=2048`.
5. **Skip `pure` (zero-ref) mode for both LoRA and 30–60 min Full SFT**: With <1 hr of single-speaker speech and conservative LR, the 2.29B base prior still causes F0 drift (+1.5 st) and cross-paragraph timbre drift when unconditioned. Always pair every trained model with 1 fixed 9–12s reference WAV (`ref` or `ultimate` / `auto`).
6. **Prevent 32 GB Full SFT disk bloat**: always use `train_voxcpm2_full_sft.py`'s `export_pure_bf16_model()` (4.62 GB total), never raw FP32 + optimizer checkpoints.
