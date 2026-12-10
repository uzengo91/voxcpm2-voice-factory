#!/usr/bin/env python3
"""
VoxCPM2 LoRA 推理模式对比与 Best-of-3 优选脚本 (eval_voxcpm2_lora.py)

对目标说话人的 LoRA 最佳验证集权重，在完全相同的 common & persona 文案上实测对比参考音引导模式：
  1. lora_ref      : LoRA + reference_wav_path（结构隔离参考音引导）
  2. lora_ultimate : LoRA + prompt_wav_path + prompt_text + reference_wav_path（Ultimate Cloning + LoRA）
  （默认跳过 pure_lora 免参考音盲读以省 33% 算力并避免音色漂移；如需消融调试可传 --include-pure）

同时执行 Best-of-3 + Whisper-large-v3-turbo 反向 CER 校对 + WavLM-SV 声纹余弦 + F0 声学优选，
自动选出每位博主的胜出推理模式，将 48kHz 最优短篇对比 WAV 写入 after_lora/，
并汇总零样本（Before）vs LoRA（After）完整对比报告到 voxcpm2_summary.json。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import oralize_for_tts
from voxcpm2_eval_utils import (
    BackAsrVerifier,
    SpeakerVerifier,
    measure_wav_acoustics,
)

DEFAULT_MODES = ["lora_ref", "lora_ultimate"]
ALL_MODES = ["pure_lora", "lora_ref", "lora_ultimate"]


def score_candidate(cos: float, f0_dev_st: float, cer: float, brk_pct: float) -> float:
    return cos - 0.004 * f0_dev_st - 0.12 * cer - 0.0005 * brk_pct


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 LoRA 多模式对比与 Best-of-3 优选")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--curated-root", type=Path, required=True)
    parser.add_argument("--lora-root", type=Path, required=True)
    parser.add_argument("--test-prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", default=["speaker_a"])
    parser.add_argument("--include-pure", action="store_true", default=False, help="调试用：额外评测 pure_lora（免参考音盲读），默认跳过")
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 108, 2026])
    args = parser.parse_args()

    sys.path.insert(0, str(args.voxcpm_repo / "src"))
    from voxcpm.core import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    out_dir = args.output_dir.resolve()
    after_dir = out_dir / "after_lora"
    cand_dir = out_dir / "lora_mode_candidates"
    after_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(args.test_prompts.read_text(encoding="utf-8"))
    zero_shot_path = out_dir / "zero_shot_baseline.json"
    zero_shot_data = json.loads(zero_shot_path.read_text(encoding="utf-8")) if zero_shot_path.exists() else {}

    curation_meta = {
        spk: json.loads((args.curated_root / spk / "curation_report.json").read_text(encoding="utf-8"))
        for spk in args.speakers
    }
    train_meta = {
        spk: json.loads((args.lora_root / spk / "lora_train_report.json").read_text(encoding="utf-8"))
        for spk in args.speakers
    }

    # Load first speaker's LoRA config to initialize VoxCPM2 with LoRA slots (optimize=False for safe hot-swap)
    first_ckpt = Path(train_meta[args.speakers[0]]["best_ckpt_dir"])
    lora_info = json.loads((first_ckpt / "lora_config.json").read_text(encoding="utf-8"))
    lora_cfg = LoRAConfig(**lora_info["lora_config"])

    print(f"[LoRA Eval] Loading VoxCPM2 base + LoRA slots (r={lora_cfg.r}, alpha={lora_cfg.alpha})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = VoxCPM.from_pretrained(
        hf_model_id=str(args.pretrained_dir),
        load_denoiser=False,
        optimize=False,
        device="cuda",
        lora_config=lora_cfg,
        lora_weights_path=str(first_ckpt),
    )
    sr = int(model.tts_model.sample_rate)
    seeds = args.seeds[: max(1, args.best_of)]
    active_modes = ALL_MODES if args.include_pure else DEFAULT_MODES

    # Warm-up
    _ = model.generate(text="你好，这是一次预热。", cfg_value=args.cfg_value, inference_timesteps=args.inference_timesteps, seed=42)
    torch.cuda.synchronize()

    # Phase 1: Generate all candidates across all speakers & modes
    raw_candidates: Dict[str, List[dict]] = {spk: [] for spk in args.speakers}
    for spk in args.speakers:
        ckpt_dir = Path(train_meta[spk]["best_ckpt_dir"])
        loaded, skipped = model.load_lora(str(ckpt_dir))
        model.set_lora_enabled(True)
        print(f"\n[LoRA Eval] Speaker={spk} | ckpt={ckpt_dir} (loaded={len(loaded)}, skipped={len(skipped)})", flush=True)

        ref_wav = curation_meta[spk]["best_ref_audio"]
        ref_text = curation_meta[spk]["best_ref_text"]
        persona_map = prompts.get("persona", {}) if isinstance(prompts.get("persona"), dict) else {}
        persona_text = persona_map.get(spk) or persona_map.get("default") or prompts["common"]

        for mode in active_modes:
            for kind, raw_text in [("common", prompts["common"]), ("persona", persona_text)]:
                tts_text = oralize_for_tts(raw_text)
                for sd in seeds:
                    gen_kwargs = dict(
                        text=tts_text,
                        cfg_value=args.cfg_value,
                        inference_timesteps=args.inference_timesteps,
                        max_len=2048,
                        normalize=False,
                        denoise=False,
                        retry_badcase=True,
                        retry_badcase_max_times=3,
                        retry_badcase_ratio_threshold=6.0,
                        seed=sd,
                    )
                    if mode == "lora_ref":
                        gen_kwargs["reference_wav_path"] = ref_wav
                    elif mode == "lora_ultimate":
                        gen_kwargs["prompt_wav_path"] = ref_wav
                        gen_kwargs["prompt_text"] = ref_text
                        gen_kwargs["reference_wav_path"] = ref_wav

                    torch.cuda.synchronize()
                    t0 = time.time()
                    wav = model.generate(**gen_kwargs)
                    torch.cuda.synchronize()
                    gen_s = time.time() - t0
                    wav = np.asarray(wav, dtype=np.float32).flatten()
                    dur_s = len(wav) / sr
                    rtf = gen_s / max(dur_s, 1e-6)

                    c_path = cand_dir / f"{spk}_{mode}_{kind}_s{sd}.wav"
                    sf.write(str(c_path), wav, sr, subtype="PCM_16")
                    raw_candidates[spk].append(
                        {
                            "speaker": spk,
                            "mode": mode,
                            "kind": kind,
                            "seed": sd,
                            "raw_text": raw_text,
                            "tts_text": tts_text,
                            "wav_path": str(c_path),
                            "sample_rate": sr,
                            "duration_sec": round(dur_s, 2),
                            "gen_sec": round(gen_s, 2),
                            "rtf": round(rtf, 4),
                        }
                    )
                    print(
                        f"  [{spk}/{mode}/{kind}/s{sd}] dur={dur_s:.2f}s gen={gen_s:.2f}s RTF={rtf:.3f}",
                        flush=True,
                    )

    peak_lora_infer_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Objective evaluation of every candidate (WavLM-SV + Whisper-large-v3-turbo + F0)
    sv = SpeakerVerifier(model_id=args.sv_model, device="cuda:0")
    asr = BackAsrVerifier(model_id=args.asr_model, device="cuda:0")

    speaker_results = {}
    after_winners = []

    for spk in args.speakers:
        centroid = sv.build_gt_centroid(Path(curation_meta[spk]["train_manifest"]))
        target_f0 = curation_meta[spk]["kept_f0_median_hz"]

        for rec in raw_candidates[spk]:
            y, fsr = sf.read(rec["wav_path"], dtype="float32")
            ac = measure_wav_acoustics(y, fsr)
            cos = sv.cosine(y, fsr, centroid)
            hyp, cer = asr.transcribe_and_cer(y, fsr, rec["tts_text"])
            f0_dev_st = abs(12.0 * math.log2(ac["f0_median_hz"] / target_f0)) if ac["f0_median_hz"] > 0 else 9.9
            sc = score_candidate(cos, f0_dev_st, cer, ac["pitch_break_pct"])
            rec.update(
                {
                    "cosine_gt": round(cos, 4),
                    "cer": round(cer, 4),
                    "asr_hyp": hyp,
                    "f0_median_hz": ac["f0_median_hz"],
                    "target_f0_hz": target_f0,
                    "f0_dev_st": round(f0_dev_st, 2),
                    "f0_iqr_st": ac["f0_iqr_st"],
                    "pitch_break_pct": ac["pitch_break_pct"],
                    "score": round(sc, 5),
                }
            )

        # Pick best-of-3 per (mode, kind), then compare modes
        mode_summary = {}
        for mode in active_modes:
            best_per_kind = {}
            for kind in ("common", "persona"):
                pool = [r for r in raw_candidates[spk] if r["mode"] == mode and r["kind"] == kind]
                pool.sort(key=lambda x: x["score"], reverse=True)
                best_per_kind[kind] = pool[0]
            avg_score = round(float(np.mean([best_per_kind[k]["score"] for k in ("common", "persona")])), 5)
            avg_cos = round(float(np.mean([best_per_kind[k]["cosine_gt"] for k in ("common", "persona")])), 4)
            avg_cer = round(float(np.mean([best_per_kind[k]["cer"] for k in ("common", "persona")])), 4)
            avg_f0_dev = round(float(np.mean([best_per_kind[k]["f0_dev_st"] for k in ("common", "persona")])), 2)
            avg_rtf = round(float(np.mean([best_per_kind[k]["rtf"] for k in ("common", "persona")])), 4)
            mode_summary[mode] = {
                "avg_score": avg_score,
                "avg_cosine_gt": avg_cos,
                "avg_cer": avg_cer,
                "avg_f0_dev_st": avg_f0_dev,
                "avg_rtf": avg_rtf,
                "best_common": best_per_kind["common"],
                "best_persona": best_per_kind["persona"],
            }
            print(
                f"  [Mode Summary {spk}/{mode}] score={avg_score:.4f} | cos={avg_cos:.4f} | "
                f"CER={avg_cer*100:.2f}% | F0_dev={avg_f0_dev:.2f}st | RTF={avg_rtf:.3f}",
                flush=True,
            )

        # Winner mode maximizes avg_score (with hard sanity preference for avg_cer <= 0.08 if any passes)
        passing_modes = [m for m in active_modes if mode_summary[m]["avg_cer"] <= 0.08] or active_modes
        winner_mode = max(passing_modes, key=lambda m: mode_summary[m]["avg_score"])
        print(f"  ==> [WINNER {spk}] mode={winner_mode} (score={mode_summary[winner_mode]['avg_score']:.4f})", flush=True)

        # Copy winning best-of-3 WAVs to after_lora/{spk}_{kind}_after.wav
        for kind in ("common", "persona"):
            win_rec = dict(mode_summary[winner_mode][f"best_{kind}"])
            dst_wav = after_dir / f"{spk}_{kind}_after.wav"
            shutil.copy2(win_rec["wav_path"], dst_wav)
            win_rec["final_wav_path"] = str(dst_wav)
            after_winners.append(win_rec)

        zs_recs = [r for r in zero_shot_data.get("records", []) if r["speaker"] == spk]
        speaker_results[spk] = {
            "curation": {
                "train_count": curation_meta[spk]["train_count"],
                "val_count": curation_meta[spk]["val_count"],
                "kept_minutes": curation_meta[spk]["kept_minutes"],
                "kept_f0_median_hz": curation_meta[spk]["kept_f0_median_hz"],
                "best_ref_audio": curation_meta[spk]["best_ref_audio"],
                "best_ref_text": curation_meta[spk]["best_ref_text"],
            },
            "training": {
                "config": train_meta[spk]["config"],
                "elapsed_sec": train_meta[spk]["elapsed_sec"],
                "peak_vram_gb": train_meta[spk]["peak_vram_gb"],
                "init_val_loss": train_meta[spk]["init_val_loss"],
                "best_val_step": train_meta[spk]["best_val_step"],
                "best_val_loss": train_meta[spk]["best_val_loss"],
                "best_ckpt_dir": train_meta[spk]["best_ckpt_dir"],
                "train_curve": train_meta[spk]["train_curve"],
                "val_curve": train_meta[spk]["val_curve"],
            },
            "before_zero_shot": {
                "avg_cosine_gt": round(float(np.mean([r["cosine_gt"] for r in zs_recs])), 4) if zs_recs else None,
                "avg_cer": round(float(np.mean([r["cer"] for r in zs_recs])), 4) if zs_recs else None,
                "avg_f0_dev_st": round(float(np.mean([r["f0_dev_st"] for r in zs_recs])), 2) if zs_recs else None,
                "avg_rtf": round(float(np.mean([r["rtf"] for r in zs_recs])), 4) if zs_recs else None,
                "records": zs_recs,
            },
            "lora_mode_comparison": mode_summary,
            "winner_mode": winner_mode,
        }

    del sv, asr
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "model": "openbmb/VoxCPM2",
        "evaluated_modes": active_modes,
        "include_pure": args.include_pure,
        "native_sample_rate": sr,
        "encoder_sample_rate": 16000,
        "peak_lora_infer_vram_gb": peak_lora_infer_vram_gb,
        "before_zero_shot_overall": {
            "avg_cosine_gt": zero_shot_data.get("avg_cosine_gt"),
            "avg_cer": zero_shot_data.get("avg_cer"),
            "avg_rtf": zero_shot_data.get("avg_rtf"),
            "peak_infer_vram_gb": zero_shot_data.get("peak_infer_vram_gb"),
        },
        "after_lora_overall": {
            "avg_cosine_gt": round(float(np.mean([r["cosine_gt"] for r in after_winners])), 4),
            "avg_cer": round(float(np.mean([r["cer"] for r in after_winners])), 4),
            "avg_f0_dev_st": round(float(np.mean([r["f0_dev_st"] for r in after_winners])), 2),
            "avg_rtf": round(float(np.mean([r["rtf"] for r in after_winners])), 4),
        },
        "speakers": speaker_results,
    }
    summary_path = out_dir / "voxcpm2_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[LORA EVAL DONE] Before(ZS) cos={summary['before_zero_shot_overall']['avg_cosine_gt']} "
        f"CER={summary['before_zero_shot_overall']['avg_cer']} -> "
        f"After(LoRA) cos={summary['after_lora_overall']['avg_cosine_gt']} "
        f"CER={summary['after_lora_overall']['avg_cer']} | RTF={summary['after_lora_overall']['avg_rtf']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
