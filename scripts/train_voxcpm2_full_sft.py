#!/usr/bin/env python3
"""
VoxCPM2 Full SFT（A100 80GB 全参微调）独立训练脚本 (train_voxcpm2_full_sft.py)

基于 OpenBMB/VoxCPM 官方 scripts/train_voxcpm_finetune.py 与 conf/voxcpm_v2/voxcpm_finetune_all.yaml：
  1. 真正全参微调（lora_config=None，仅冻结 AudioVAE，其余 ~2B LM + DiT + LocalEncoder + Projections 全参可训练）。
  2. A100 80GB 高效 bf16 autocast + FP32 主权重 + fused AdamW，支持 batch_size=2 x grad_accum_steps=8 (有效 batch=16)
     或 4x4，lr=1e-5，10% warmup + cosine decay，max_steps=350（若训练样本 >180 条自动可扩至 400）。
  3. 内存预加载 16kHz 音频波形（完全免疫 datasets/torchcodec 版本冲突且零 I/O 阻塞），严格使用官方
     HFVoxCPMDataset.collate_fn + BatchProcessor 与 AudioFeatureProcessingPacker。
  4. 关键防坑：
     - 每 25 步在全部 8 条留出验证集上用固定 RNG（fork_rng × 2 passes）计算低方差确定性 val_loss，
       自动保存验证集最优纯净 bf16 推理目录 model_bf16/；
     - 连续 3 次验证上升自动早停（防过拟合忘词）；
     - model_bf16/ 中的 model.safetensors 显式转为 torch.bfloat16（~4.1–4.6 GB），同步复制
       config.json / audiovae / tokenizer 文件，绝不保存 16 GB 的 optimizer.pth 或多余 latest/ 副本！
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"


RUNTIME_COPY_FILES = [
    "config.json",
    "audiovae.pth",
    "audiovae.safetensors",
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenization_voxcpm2.py",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
]


class InMemoryVoxCPMDataset(Dataset):
    """直接用 soundfile+librosa 预加载全部 16kHz 音频至 RAM，与官方 HFVoxCPMDataset.collate_fn 完全兼容。"""

    def __init__(
        self,
        manifest_path: Path,
        tokenizer,
        sample_rate: int = 16000,
        max_sample_tokens: int = 0,
        audio_vae_fps: float = 25.0,
        patch_size: int = 4,
    ):
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.samples: List[dict] = []
        dropped = 0
        for row in rows:
            wav_path = Path(row["audio"])
            text = str(row["text"])
            text_ids = tokenizer(text)
            dur = float(row.get("duration") or sf.info(str(wav_path)).duration)
            t_vae = math.ceil(dur * audio_vae_fps)
            t_seq = math.ceil(t_vae / patch_size)
            est_len = len(text_ids) + t_seq + 2
            if max_sample_tokens > 0 and est_len > max_sample_tokens:
                dropped += 1
                continue

            y, sr = sf.read(str(wav_path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != sample_rate:
                y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
            self.samples.append(
                {
                    "text_ids": text_ids,
                    "audio_array": np.asarray(y, dtype=np.float32),
                    "audio_sampling_rate": sample_rate,
                    "dataset_id": int(row.get("dataset_id", 0)),
                    "is_prompt": bool(row.get("is_prompt", False)),
                    "duration": dur,
                    "audio_path": str(wav_path),
                }
            )
        self.dropped = dropped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def export_pure_bf16_model(
    model: torch.nn.Module,
    pretrained_dir: Path,
    export_dir: Path,
    meta: Optional[dict] = None,
) -> dict:
    """将全参模型显式转为纯净 torch.bfloat16 safetensors，复制必要推理文件，不留 optimizer/latest 垃圾。"""
    tmp_dir = export_dir.parent / f".{export_dir.name}_staging"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    full_state = model.state_dict()
    bf16_state = {}
    for k, v in full_state.items():
        if k.startswith("audio_vae."):
            continue
        t = v.detach().to(device="cpu")
        if t.is_floating_point():
            t = t.to(dtype=torch.bfloat16)
        bf16_state[k] = t.contiguous()

    sf_path = tmp_dir / "model.safetensors"
    save_file(bf16_state, str(sf_path))
    del bf16_state

    for fname in RUNTIME_COPY_FILES:
        src = pretrained_dir / fname
        if src.exists():
            shutil.copy2(src, tmp_dir / fname)

    if meta is not None:
        (tmp_dir / "full_sft_checkpoint_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # Atomic swap into export_dir
    if export_dir.exists():
        shutil.rmtree(export_dir)
    tmp_dir.rename(export_dir)

    files_info = {}
    total_bytes = 0
    for p in sorted(export_dir.iterdir()):
        if p.is_file():
            sz = p.stat().st_size
            files_info[p.name] = sz
            total_bytes += sz
    return {
        "dir": str(export_dir),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "files": files_info,
    }


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    batch_processor,
    lambdas: Dict[str, float],
    device: torch.device,
    eval_passes: int = 2,
    eval_seed: int = 12345,
) -> dict:
    """在全部留出验证集上用固定 RNG 执行多轮前向，消除扩散时间步采样抖动。"""
    model.eval()
    total_losses: List[float] = []
    sub_losses: Dict[str, List[float]] = {}

    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(eval_seed)
        torch.cuda.manual_seed_all(eval_seed)
        for _ in range(eval_passes):
            for batch in val_loader:
                processed = batch_processor(batch)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(
                        processed["text_tokens"],
                        processed["text_mask"],
                        processed["audio_feats"],
                        processed["audio_mask"],
                        processed["loss_mask"],
                        processed["position_ids"],
                        processed["labels"],
                        progress=0.0,
                        sample_generate=False,
                    )
                tot = 0.0
                for key, value in outputs.items():
                    if key.startswith("loss/"):
                        v = float(value.detach().float().item())
                        sub_losses.setdefault(key, []).append(v)
                        tot += lambdas.get(key, 1.0) * v
                total_losses.append(tot)

    model.train()
    metrics = {"loss/total": round(float(np.mean(total_losses)), 6)}
    for k, vals in sub_losses.items():
        metrics[k] = round(float(np.mean(vals)), 6)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 Full SFT（A100 80GB / 40GB 全参微调）")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speaker", type=str, default="speaker", help="目标说话人 ID（记录到训练报告与模型元数据）")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--use-8bit-adam", action="store_true", default=False,
                        help="启用 bitsandbytes AdamW8bit（面向 A100 40GB，显存从 ~65GB 降至 ~32GB）")
    parser.add_argument("--max-steps", type=int, default=350, help="<=0 时自动按样本量取 350/400")
    parser.add_argument("--auto-scale-steps", action="store_true", default=True)
    parser.add_argument("--no-auto-scale-steps", dest="auto_scale_steps", action="store_false")
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--valid-interval", type=int, default=25)
    parser.add_argument("--early-stop-rises", type=int, default=3, help="连续上升多少次触发早停")
    parser.add_argument("--min-steps-before-early-stop", type=int, default=100)
    parser.add_argument("--eval-passes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-ping-cmd", type=str, default="", help="可选进度上报命令前缀")
    args = parser.parse_args()

    sys.path.insert(0, str(args.voxcpm_repo / "src"))
    from voxcpm.model import VoxCPM2Model
    from voxcpm.training.data import BatchProcessor, HFVoxCPMDataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0")
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "model_bf16"
    pretrained_dir = args.pretrained_dir.resolve()

    print(f"[FullSFT] Loading VoxCPM2Model in FULL SFT mode (lora_config=None) from {pretrained_dir} ...", flush=True)
    model = VoxCPM2Model.from_local(
        str(pretrained_dir),
        optimize=False,
        training=True,
        lora_config=None,
    )
    tokenizer = model.text_tokenizer
    expected_sr = int(model.audio_vae.sample_rate)
    audio_vae_fps = float(model.audio_vae.sample_rate) / float(model.audio_vae.hop_length)
    patch_size = int(model.config.patch_size)
    max_sample_tokens = args.max_batch_tokens // args.batch_size if args.max_batch_tokens > 0 else 0

    print(f"[FullSFT] Preloading train & val datasets into RAM (encoder_sr={expected_sr}Hz, max_sample_tokens={max_sample_tokens})...", flush=True)
    train_ds = InMemoryVoxCPMDataset(
        args.train_manifest,
        tokenizer,
        sample_rate=expected_sr,
        max_sample_tokens=max_sample_tokens,
        audio_vae_fps=audio_vae_fps,
        patch_size=patch_size,
    )
    val_ds = InMemoryVoxCPMDataset(
        args.val_manifest,
        tokenizer,
        sample_rate=expected_sr,
        max_sample_tokens=0,
        audio_vae_fps=audio_vae_fps,
        patch_size=patch_size,
    )
    print(
        f"[FullSFT] Loaded train={len(train_ds)} clips (dropped={train_ds.dropped}), val={len(val_ds)} clips",
        flush=True,
    )

    max_steps = args.max_steps
    if args.auto_scale_steps and len(train_ds) > 180 and max_steps == 350:
        max_steps = 400
    warmup_steps = max(1, int(round(max_steps * args.warmup_ratio)))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=HFVoxCPMDataset.collate_fn,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=0,
        collate_fn=HFVoxCPMDataset.collate_fn,
        drop_last=False,
        pin_memory=True,
    )

    batch_processor = BatchProcessor(
        config=model.config,
        audio_vae=model.audio_vae,
        dataset_cnt=1,
        device=device,
    )
    # Match official script: detach audio_vae from main model (it stays inside batch_processor on GPU, frozen)
    del model.audio_vae
    model.device = device
    model = model.to(device)
    model.train()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"[FullSFT] Parameters: trainable={trainable_params:,} ({trainable_params/1e6:.2f}M) | "
        f"frozen_in_main={frozen_params:,} | eff_batch={args.batch_size * args.grad_accum_steps} | "
        f"lr={args.learning_rate} | max_steps={max_steps} | warmup={warmup_steps} | "
        f"est_epochs={(max_steps * args.batch_size * args.grad_accum_steps)/max(1, len(train_ds)):.1f}",
        flush=True,
    )

    trainable_list = [p for p in model.parameters() if p.requires_grad]
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise RuntimeError(
                "--use-8bit-adam requires bitsandbytes (`pip install -U bitsandbytes`)."
            ) from exc
        optimizer = bnb.optim.AdamW8bit(
            trainable_list,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        optimizer_name = "AdamW8bit"
    else:
        optimizer = AdamW(
            trainable_list,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            fused=True,
        )
        optimizer_name = "AdamW_fused"
    print(f"[FullSFT] Optimizer: {optimizer_name}", flush=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )

    lambdas = {"loss/diff": 1.0, "loss/stop": 1.0}
    train_curve: List[dict] = []
    val_curve: List[dict] = []

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    # Step 0 baseline validation
    v0 = evaluate_validation(model, val_loader, batch_processor, lambdas, device, eval_passes=args.eval_passes)
    v0["step"] = 0
    val_curve.append(v0)
    print(f"[val] step 0: total={v0['loss/total']:.6f}, diff={v0.get('loss/diff', 0):.6f}, stop={v0.get('loss/stop', 0):.6f}", flush=True)

    best_val_loss = float("inf")
    best_val_step = 0
    best_export_info = None
    prev_val_loss = v0["loss/total"]
    consecutive_rises = 0
    early_stopped = False
    early_stop_reason = None

    train_iter = iter(train_loader)

    def next_batch():
        nonlocal train_iter
        try:
            return next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            return next(train_iter)

    last_log_t = time.time()
    completed_steps = 0

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_accum: Dict[str, float] = {}

        for _ in range(args.grad_accum_steps):
            batch = next_batch()
            processed = batch_processor(batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(
                    processed["text_tokens"],
                    processed["text_mask"],
                    processed["audio_feats"],
                    processed["audio_mask"],
                    processed["loss_mask"],
                    processed["position_ids"],
                    processed["labels"],
                    progress=step / max(1, max_steps),
                )
                total_loss = 0.0
                for key, value in outputs.items():
                    if key.startswith("loss/"):
                        w = lambdas.get(key, 1.0)
                        total_loss = total_loss + value * w / args.grad_accum_steps
                        step_loss_accum[key] = step_loss_accum.get(key, 0.0) + float(value.detach().float().item()) / args.grad_accum_steps

            total_loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        completed_steps = step

        if step == 1 or step % args.log_interval == 0 or step == max_steps:
            now = time.time()
            dt = now - last_log_t
            last_log_t = now
            epoch = (step * args.batch_size * args.grad_accum_steps) / max(1, len(train_ds))
            lr_now = float(optimizer.param_groups[0]["lr"])
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "step": step,
                "epoch": round(epoch, 2),
                "lr": lr_now,
                "grad_norm": round(grad_norm, 4),
                "loss/diff": round(step_loss_accum.get("loss/diff", 0.0), 6),
                "loss/stop": round(step_loss_accum.get("loss/stop", 0.0), 6),
                "loss/total": round(
                    sum(lambdas.get(k, 1.0) * v for k, v in step_loss_accum.items()), 6
                ),
                "interval_sec": round(dt, 2),
                "peak_vram_gb": round(vram_gb, 2),
            }
            train_curve.append(rec)
            print(
                f"[train] step {step:3d}/{max_steps} (ep={epoch:4.1f}) | "
                f"total={rec['loss/total']:.4f} diff={rec['loss/diff']:.4f} stop={rec['loss/stop']:.4f} | "
                f"gnorm={grad_norm:.3f} lr={lr_now:.2e} | peak_vram={vram_gb:.2f}GB | {dt:.1f}s",
                flush=True,
            )

        if step % args.valid_interval == 0 or step == max_steps:
            vm = evaluate_validation(model, val_loader, batch_processor, lambdas, device, eval_passes=args.eval_passes)
            vm["step"] = step
            vm["epoch"] = round((step * args.batch_size * args.grad_accum_steps) / max(1, len(train_ds)), 2)
            val_curve.append(vm)
            cur_val = vm["loss/total"]

            if cur_val < best_val_loss:
                best_val_loss = cur_val
                best_val_step = step
                consecutive_rises = 0
                best_export_info = export_pure_bf16_model(
                    model,
                    pretrained_dir,
                    export_dir,
                    meta={
                        "speaker": args.speaker,
                        "step": step,
                        "epoch": vm["epoch"],
                        "val_loss_total": cur_val,
                        "val_loss_diff": vm.get("loss/diff"),
                        "val_loss_stop": vm.get("loss/stop"),
                        "dtype": "bfloat16",
                        "training_type": "full_sft",
                    },
                )
                print(
                    f"[val] step {step:3d}: total={cur_val:.6f} (diff={vm.get('loss/diff',0):.6f}, stop={vm.get('loss/stop',0):.6f}) "
                    f"*** NEW BEST -> saved pure bf16 model ({best_export_info['total_gb']} GB) ***",
                    flush=True,
                )
            else:
                if cur_val > prev_val_loss:
                    consecutive_rises += 1
                else:
                    consecutive_rises = 0
                print(
                    f"[val] step {step:3d}: total={cur_val:.6f} (diff={vm.get('loss/diff',0):.6f}, stop={vm.get('loss/stop',0):.6f}) "
                    f"| best@{best_val_step}={best_val_loss:.6f} | consecutive_rises={consecutive_rises}/{args.early_stop_rises}",
                    flush=True,
                )
            prev_val_loss = cur_val

            if args.task_ping_cmd:
                pct = min(72, 30 + int(42 * step / max(1, max_steps)))
                os.system(
                    f'{args.task_ping_cmd} --progress {pct} --text "Full SFT step {step}/{max_steps} | val={cur_val:.4f} (best@{best_val_step}={best_val_loss:.4f})"'
                )

            if step >= args.min_steps_before_early_stop and consecutive_rises >= args.early_stop_rises:
                early_stopped = True
                early_stop_reason = (
                    f"val_loss rose {consecutive_rises} consecutive times "
                    f"(best@{best_val_step}={best_val_loss:.6f}, current@{step}={cur_val:.6f})"
                )
                print(f"[FullSFT EARLY STOP] {early_stop_reason}", flush=True)
                break

    elapsed_sec = round(time.time() - t_start, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    # Safety: if somehow best_export_info wasn't created, save current
    if best_export_info is None:
        best_val_step = completed_steps
        best_val_loss = val_curve[-1]["loss/total"]
        best_export_info = export_pure_bf16_model(model, pretrained_dir, export_dir, meta={"step": completed_steps})

    report = {
        "speaker": args.speaker,
        "training_type": "voxcpm2_full_sft",
        "lora_enabled": False,
        "gpu_name": torch.cuda.get_device_name(device),
        "trainable_params": trainable_params,
        "trainable_params_millions": round(trainable_params / 1e6, 2),
        "train_clips": len(train_ds),
        "val_clips": len(val_ds),
        "config": {
            "pretrained_path": str(pretrained_dir),
            "train_manifest": str(args.train_manifest.resolve()),
            "val_manifest": str(args.val_manifest.resolve()),
            "sample_rate": expected_sr,
            "out_sample_rate": 48000,
            "optimizer": optimizer_name,
            "use_8bit_adam": args.use_8bit_adam,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_batch_size": args.batch_size * args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "max_steps": max_steps,
            "warmup_steps": warmup_steps,
            "max_batch_tokens": args.max_batch_tokens,
            "max_grad_norm": args.max_grad_norm,
            "valid_interval": args.valid_interval,
            "early_stop_rises": args.early_stop_rises,
            "eval_passes": args.eval_passes,
            "seed": args.seed,
        },
        "completed_steps": completed_steps,
        "elapsed_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "init_val_loss": v0["loss/total"],
        "best_val_step": best_val_step,
        "best_val_loss": best_val_loss,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "model_bf16": best_export_info,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }
    (out_dir / "full_sft_train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[FULL SFT DONE] steps={completed_steps}/{max_steps} | time={elapsed_sec}s ({elapsed_sec/60:.1f}m) | "
        f"peak_vram={peak_vram_gb}GB | val_loss: {v0['loss/total']:.4f} -> best@{best_val_step}={best_val_loss:.4f} | "
        f"model_bf16={best_export_info['total_gb']}GB ({best_export_info['total_bytes']:,} bytes)",
        flush=True,
    )

    del model, optimizer, scheduler, batch_processor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
