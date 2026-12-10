#!/usr/bin/env python3
"""
VoxCPM2 L4 安全适配 LoRA 微调编排器 (train_voxcpm2_lora.py)

面向 22.5 GB L4 显存，严格调用 OpenBMB/VoxCPM 官方 scripts/train_voxcpm_finetune.py，
为目标说话人分别生成符合 conf/voxcpm_v2/voxcpm_finetune_lora.yaml
的配置文件、运行 LoRA 微调、监控训练/验证 loss 收敛曲线与峰值显存、清理非必要大体积优化器状态，
并输出带最佳验证集步数推荐的 lora_training_report.json。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


TRAIN_RE = re.compile(r"^\[train\]\s+step\s+(\d+):\s+(.*)$")
VAL_RE = re.compile(r"^\[val\]\s+step\s+(\d+):\s+(.*)$")


def _parse_kv(raw: str) -> Dict[str, float]:
    out = {}
    for part in raw.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip()
        v = v.strip().rstrip("s")
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def parse_train_log(log_path: Path) -> Tuple[List[dict], List[dict]]:
    train_curve: List[dict] = []
    val_curve: List[dict] = []
    if not log_path.exists():
        return train_curve, val_curve
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        m_tr = TRAIN_RE.match(line)
        if m_tr:
            step = int(m_tr.group(1))
            kv = _parse_kv(m_tr.group(2))
            kv["step"] = step
            train_curve.append(kv)
            continue
        m_va = VAL_RE.match(line)
        if m_va:
            step = int(m_va.group(1))
            kv = _parse_kv(m_va.group(2))
            kv["step"] = step
            val_curve.append(kv)
    return train_curve, val_curve


def query_gpu_mem_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return max(int(x.strip()) for x in out.splitlines() if x.strip())
    except Exception:
        return 0


def train_one_speaker(
    speaker: str,
    voxcpm_repo: Path,
    pretrained_dir: Path,
    curated_dir: Path,
    lora_root: Path,
    args,
) -> dict:
    spk_dir = (lora_root / speaker).resolve()
    ckpt_dir = spk_dir / "checkpoints"
    tb_dir = spk_dir / "tensorboard"
    if args.fresh and spk_dir.exists():
        shutil.rmtree(spk_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    curation_rep = json.loads((curated_dir / "curation_report.json").read_text(encoding="utf-8"))
    train_manifest = str(Path(curation_rep["train_manifest"]).resolve())
    val_manifest = str(Path(curation_rep["val_manifest"]).resolve())

    cfg = {
        "pretrained_path": str(pretrained_dir.resolve()),
        "train_manifest": train_manifest,
        "val_manifest": val_manifest,
        "sample_rate": 16000,      # VoxCPM2 AudioVAE encoder input rate
        "out_sample_rate": 48000,  # VoxCPM2 AudioVAE decoder output rate
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "num_workers": args.num_workers,
        "preprocessing_num_workers": args.preprocessing_num_workers,
        "num_iters": args.num_iters,
        "log_interval": args.log_interval,
        "valid_interval": args.valid_interval,
        "save_interval": args.save_interval,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_steps": args.num_iters,
        "max_batch_tokens": args.max_batch_tokens,
        "max_grad_norm": args.max_grad_norm,
        "save_path": str(ckpt_dir),
        "tensorboard": str(tb_dir),
        "lambdas": {
            "loss/diff": 1.0,
            "loss/stop": 1.0,
        },
        "lora": {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": False,
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
        },
    }

    cfg_path = spk_dir / "voxcpm_finetune_lora.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(
        f"\n================ [LoRA Train: {speaker}] ================\n"
        f"  train_clips={curation_rep['train_count']} | val_clips={curation_rep['val_count']} | "
        f"bs={args.batch_size} x accum={args.grad_accum_steps} (eff={args.batch_size*args.grad_accum_steps}) | "
        f"iters={args.num_iters} | lr={args.learning_rate} | r={args.lora_r}/a={args.lora_alpha}/drop={args.lora_dropout}",
        flush=True,
    )

    peak_vram = {"mb": 0}
    stop_monitor = threading.Event()

    def _mon():
        while not stop_monitor.is_set():
            m = query_gpu_mem_mb()
            if m > peak_vram["mb"]:
                peak_vram["mb"] = m
            stop_monitor.wait(2.0)

    mon_thread = threading.Thread(target=_mon, daemon=True)
    mon_thread.start()

    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(voxcpm_repo / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        str(voxcpm_repo / "scripts" / "train_voxcpm_finetune.py"),
        "--config_path",
        str(cfg_path),
    ]
    proc = subprocess.run(cmd, cwd=str(voxcpm_repo), env=env)
    elapsed_sec = time.time() - t0
    stop_monitor.set()
    mon_thread.join(timeout=3.0)

    if proc.returncode != 0:
        raise RuntimeError(f"VoxCPM2 LoRA training failed for {speaker} (exit={proc.returncode})")

    train_log = ckpt_dir / "train.log"
    train_curve, val_curve = parse_train_log(train_log)

    # Prune large optimizer/scheduler state files from step checkpoints to keep disk lean
    saved_steps = []
    for d in sorted(ckpt_dir.glob("step_*")):
        if not d.is_dir():
            continue
        if (d / "lora_weights.safetensors").exists() or (d / "lora_weights.ckpt").exists():
            try:
                step_num = int(d.name.split("_")[1])
            except Exception:
                continue
            saved_steps.append(step_num)
            for heavy in ("optimizer.pth", "scheduler.pth"):
                p = d / heavy
                if p.exists():
                    p.unlink()
    for heavy in ("optimizer.pth", "scheduler.pth"):
        p = ckpt_dir / "latest" / heavy
        if p.exists():
            p.unlink()

    # Select best validation checkpoint (step > 0 that actually has a saved LoRA checkpoint)
    val_nonzero = [v for v in val_curve if v["step"] > 0 and v["step"] in saved_steps and "loss/total" in v]
    if not val_nonzero:
        # Match nearest saved step if validation step was e.g. num_iters-1
        val_candidates = [v for v in val_curve if v["step"] > 0 and "loss/total" in v]
        if val_candidates and saved_steps:
            best_v = min(val_candidates, key=lambda x: x["loss/total"])
            best_step = min(saved_steps, key=lambda s: abs(s - best_v["step"]))
            best_val_loss = best_v["loss/total"]
        else:
            best_step = max(saved_steps) if saved_steps else args.num_iters
            best_val_loss = None
    else:
        best_v = min(val_nonzero, key=lambda x: x["loss/total"])
        best_step = int(best_v["step"])
        best_val_loss = round(float(best_v["loss/total"]), 6)

    init_val_loss = None
    for v in val_curve:
        if v["step"] == 0 and "loss/total" in v:
            init_val_loss = round(float(v["loss/total"]), 6)
            break

    best_ckpt_dir = str(ckpt_dir / f"step_{best_step:07d}")
    if not Path(best_ckpt_dir).exists():
        best_ckpt_dir = str(ckpt_dir / "latest")

    # Also copy best checkpoint to ckpt_dir/best_val for convenience
    best_alias = ckpt_dir / "best_val"
    if best_alias.exists():
        shutil.rmtree(best_alias)
    shutil.copytree(best_ckpt_dir, best_alias)

    report = {
        "speaker": speaker,
        "config": cfg,
        "train_clips": curation_rep["train_count"],
        "val_clips": curation_rep["val_count"],
        "elapsed_sec": round(elapsed_sec, 1),
        "peak_vram_gb": round(peak_vram["mb"] / 1024.0, 2),
        "saved_steps": saved_steps,
        "init_val_loss": init_val_loss,
        "best_val_step": best_step,
        "best_val_loss": best_val_loss,
        "best_ckpt_dir": str(best_alias),
        "best_raw_ckpt_dir": best_ckpt_dir,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }
    (spk_dir / "lora_train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{speaker} LoRA DONE] time={elapsed_sec:.1f}s | peak_vram={report['peak_vram_gb']}GB | "
        f"val_loss: step0={init_val_loss} -> best@{best_step}={best_val_loss} | saved={best_alias}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="批量训练三位博主 VoxCPM2 LoRA")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--curated-root", type=Path, required=True)
    parser.add_argument("--lora-root", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", default=["speaker_a"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--preprocessing-num-workers", type=int, default=4)
    parser.add_argument("--num-iters", type=int, default=180)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--valid-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--fresh", action="store_true", default=False)
    args = parser.parse_args()

    all_reports = {}
    for spk in args.speakers:
        all_reports[spk] = train_one_speaker(
            speaker=spk,
            voxcpm_repo=args.voxcpm_repo,
            pretrained_dir=args.pretrained_dir,
            curated_dir=args.curated_root / spk,
            lora_root=args.lora_root,
            args=args,
        )

    args.lora_root.mkdir(parents=True, exist_ok=True)
    (args.lora_root / "lora_training_summary.json").write_text(
        json.dumps(all_reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[ALL LORA TRAININGS DONE]", flush=True)


if __name__ == "__main__":
    main()
