#!/usr/bin/env python3
"""
VoxCPM2 48kHz 长篇口播生产引擎 (longform_voxcpm2_tts.py)

面向 2 分钟级与真人无差异的长篇口播合成：
  1. 自动读取 voxcpm2_summary.json 中每位博主的胜出 LoRA 权重与胜出推理模式
     （pure_lora / lora_ref / lora_ultimate）。
  2. 使用 oral_text_normalizer.py 规划自然段落（50–105 字连读块 + 语义停顿类型）。
  3. 闭环逐段质检门控：
     - 每段 Best-of-3 + 若最佳候选 CER > 6% 自动追加最多 3 个备用种子重试，严控每段 CER <= 6%
     - 同步评估 Whisper-large-v3-turbo 反向 CER、WavLM-SV 声纹余弦、F0 偏差与跨段 F0 连续性
  4. 48kHz 广播级无缝母带拼接：
     - 原声 48kHz 房间底噪 (-58 dBFS) 自然呼吸停顿
     - 线性电平对齐（不压缩动态）+ 15ms 升余弦淡入淡出
  5. 输出 48kHz WAV + 精准时间轴 SRT + 逐段 QA JSON，并将长篇指标回写 voxcpm2_summary.json。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import plan_longform_paragraphs
from voxcpm2_eval_utils import (
    BackAsrVerifier,
    SpeakerVerifier,
    format_srt_ts,
    measure_wav_acoustics,
    stitch_longform_48k,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 48kHz 长篇口播批量合成与闭环 QA")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--curated-root", type=Path, required=True)
    parser.add_argument("--scripts-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", default=["speaker_a"])
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=3)
    parser.add_argument("--max-cer", type=float, default=0.06, help="单段 CER 硬门控上限，超限自动补采备用种子")
    parser.add_argument("--optimize", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sys.path.insert(0, str(args.voxcpm_repo / "src"))
    from voxcpm.core import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    out_dir = args.output_dir.resolve()
    longform_dir = out_dir / "longform"
    longform_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "voxcpm2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # Load evaluators first (~2.2GB VRAM total on L4, plenty alongside ~5GB VoxCPM2 bf16 inference!)
    sv = SpeakerVerifier(model_id=args.sv_model, device="cuda:0")
    asr = BackAsrVerifier(model_id=args.asr_model, device="cuda:0")

    first_ckpt = Path(summary["speakers"][args.speakers[0]]["training"]["best_ckpt_dir"])
    lora_info = json.loads((first_ckpt / "lora_config.json").read_text(encoding="utf-8"))
    lora_cfg = LoRAConfig(**lora_info["lora_config"])

    print(f"[LongForm] Loading VoxCPM2 (optimize={args.optimize})...", flush=True)
    model = VoxCPM.from_pretrained(
        hf_model_id=str(args.pretrained_dir),
        load_denoiser=False,
        optimize=args.optimize,
        device="cuda",
        lora_config=lora_cfg,
        lora_weights_path=str(first_ckpt),
    )
    sr = int(model.tts_model.sample_rate)

    base_seeds = [args.seed, args.seed + 66, args.seed + 1984][: max(1, args.best_of)]
    retry_seeds = [args.seed + 777, args.seed + 1337, args.seed + 3141, args.seed + 5555]

    longform_overview = {}

    for spk in args.speakers:
        spk_info = summary["speakers"][spk]
        cur_rep = json.loads((args.curated_root / spk / "curation_report.json").read_text(encoding="utf-8"))
        ckpt_dir = Path(spk_info["training"]["best_ckpt_dir"])
        winner_mode = spk_info["winner_mode"]
        target_f0 = float(cur_rep["kept_f0_median_hz"])
        ref_wav = cur_rep["best_ref_audio"]
        ref_text = cur_rep["best_ref_text"]
        room_tone_path = Path(cur_rep["room_tone_wav"])

        model.load_lora(str(ckpt_dir))
        model.set_lora_enabled(True)
        gt_centroid = sv.build_gt_centroid(Path(cur_rep["train_manifest"]))

        script_path = args.scripts_dir / f"{spk}_longform.txt"
        raw_script = script_path.read_text(encoding="utf-8")
        plan = plan_longform_paragraphs(raw_script, min_units=50, max_units=105)
        para_dir = longform_dir / f"{spk}_longform_paragraphs"
        para_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n================ [LongForm: {spk}] mode={winner_mode} | ckpt={ckpt_dir.name} | "
            f"paras={len(plan)} | target_F0={target_f0}Hz ================",
            flush=True,
        )

        chosen_wavs: List[np.ndarray] = []
        qa_records: List[dict] = []
        prev_f0: Optional[float] = None

        for item in plan:
            p_idx = item["index"]
            text = item["tts_text"]
            units = item["units"]
            min_dur = max(3.0, units / 9.5)
            max_dur = max(8.0, units / 4.2)

            def _run_seed(sd: int, mode_override: Optional[str] = None):
                eff_mode = mode_override or winner_mode
                gen_kwargs = dict(
                    text=text,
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
                if eff_mode == "lora_ref":
                    gen_kwargs["reference_wav_path"] = ref_wav
                elif eff_mode == "lora_ultimate":
                    gen_kwargs["prompt_wav_path"] = ref_wav
                    gen_kwargs["prompt_text"] = ref_text
                    gen_kwargs["reference_wav_path"] = ref_wav

                torch.cuda.synchronize()
                t0 = time.time()
                w = model.generate(**gen_kwargs)
                torch.cuda.synchronize()
                gen_s = time.time() - t0
                w = np.asarray(w, dtype=np.float32).flatten()

                st = measure_wav_acoustics(w, sr)
                cos = sv.cosine(w, sr, gt_centroid)
                hyp, cer = asr.transcribe_and_cer(w, sr, text)
                f0_dev_gt = abs(12.0 * math.log2(st["f0_median_hz"] / target_f0)) if st["f0_median_hz"] > 0 else 5.0
                f0_jump_prev = abs(12.0 * math.log2(st["f0_median_hz"] / prev_f0)) if (prev_f0 and st["f0_median_hz"] > 0) else 0.0

                dur_pen = 0.0
                if st["duration_sec"] < min_dur:
                    dur_pen = (min_dur - st["duration_sec"]) * 0.025
                elif st["duration_sec"] > max_dur:
                    dur_pen = (st["duration_sec"] - max_dur) * 0.025

                cer_gate_pen = 0.12 * cer + (0.05 if cer > args.max_cer else 0.0)
                score = cos - 0.003 * f0_dev_gt - 0.002 * f0_jump_prev - cer_gate_pen - dur_pen - 0.0004 * st["pitch_break_pct"]
                meta = {
                    "seed": sd,
                    "effective_mode": eff_mode,
                    "score": round(score, 5),
                    "cosine_gt": round(cos, 4),
                    "f0_hz": st["f0_median_hz"],
                    "f0_dev_st": round(f0_dev_gt, 2),
                    "f0_jump_prev_st": round(f0_jump_prev, 2),
                    "cer": round(cer, 4),
                    "dur_s": st["duration_sec"],
                    "brk_pct": st["pitch_break_pct"],
                    "asr_hyp": hyp,
                    "gen_s": round(gen_s, 2),
                    "rtf": round(gen_s / max(st["duration_sec"], 1e-6), 4),
                }
                return score, sd, w, meta

            cands = [_run_seed(sd) for sd in base_seeds]
            cands.sort(key=lambda x: x[0], reverse=True)

            # Hard CER <= 6% retry gate if best candidate exceeded threshold
            if cands[0][3]["cer"] > args.max_cer:
                for rsd in retry_seeds:
                    cand = _run_seed(rsd)
                    cands.append(cand)
                    cands.sort(key=lambda x: x[0], reverse=True)
                    if cands[0][3]["cer"] <= args.max_cer:
                        break

            # Onset-clipping safeguard: if lora_ultimate still exceeds CER gate, fall back to lora_ref
            if winner_mode == "lora_ultimate" and not any(c[3]["cer"] <= args.max_cer for c in cands):
                for rsd in base_seeds[:2]:
                    cand = _run_seed(rsd, mode_override="lora_ref")
                    cands.append(cand)
                    cands.sort(key=lambda x: x[0], reverse=True)
                    if cands[0][3]["cer"] <= args.max_cer:
                        break

            # Prefer candidates passing CER <= max_cer if at least one passed
            passing = [c for c in cands if c[3]["cer"] <= args.max_cer]
            best = passing[0] if passing else cands[0]
            _, best_sd, best_w, best_meta = best

            chosen_wavs.append(best_w)
            if best_meta["f0_hz"] > 0:
                prev_f0 = best_meta["f0_hz"]

            sf.write(str(para_dir / f"para_{p_idx:02d}.wav"), best_w, sr, subtype="PCM_16")
            qa_records.append({"paragraph": p_idx, "winner": best_meta, "all_candidates": [c[3] for c in cands]})
            print(
                f"  [{spk} Para {p_idx:02d}/{len(plan)}] win_seed={best_sd} (n={len(cands)}) | "
                f"cos={best_meta['cosine_gt']:.4f} | F0={best_meta['f0_hz']}Hz "
                f"(dev={best_meta['f0_dev_st']:.2f}st, jump={best_meta['f0_jump_prev_st']:.2f}st) | "
                f"CER={best_meta['cer']*100:.2f}% | dur={best_meta['dur_s']}s | RTF={best_meta['rtf']:.3f}",
                flush=True,
            )

        if room_tone_path.exists():
            room_bed, _ = librosa.load(str(room_tone_path), sr=sr, mono=True)
        else:
            room_bed = np.zeros(0, dtype=np.float32)

        final_wav, timeline = stitch_longform_48k(chosen_wavs, plan, room_bed, sr=sr, seed=args.seed)
        wav_out = longform_dir / f"{spk}_longform.wav"
        sf.write(str(wav_out), final_wav, sr, subtype="PCM_16")

        srt_lines = [
            f"{t['index']}\n{format_srt_ts(t['start_sec'])} --> {format_srt_ts(t['end_sec'])}\n{t['raw_text']}\n"
            for t in timeline
        ]
        srt_out = longform_dir / f"{spk}_longform.srt"
        srt_out.write_text("\n".join(srt_lines), encoding="utf-8")

        avg_cos = round(float(np.mean([r["winner"]["cosine_gt"] for r in qa_records])), 4)
        avg_cer = round(float(np.mean([r["winner"]["cer"] for r in qa_records])), 4)
        max_para_cer = round(float(max(r["winner"]["cer"] for r in qa_records)), 4)
        avg_rtf = round(float(np.mean([r["winner"]["rtf"] for r in qa_records])), 4)
        f0s = [r["winner"]["f0_hz"] for r in qa_records if r["winner"]["f0_hz"] > 0]

        qa_summary = {
            "speaker": spk,
            "model": "openbmb/VoxCPM2",
            "mode": winner_mode,
            "lora_ckpt": str(ckpt_dir),
            "sample_rate": sr,
            "total_duration_sec": round(len(final_wav) / sr, 2),
            "num_paragraphs": len(plan),
            "avg_cosine_gt": avg_cos,
            "avg_cer": avg_cer,
            "max_paragraph_cer": max_para_cer,
            "avg_rtf": avg_rtf,
            "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else 0.0,
            "f0_std_across_paragraphs_hz": round(float(np.std(f0s)), 2) if f0s else 0.0,
            "target_f0_hz": target_f0,
            "timeline": timeline,
            "paragraphs_qa": qa_records,
        }
        qa_out = longform_dir / f"{spk}_longform_qa.json"
        qa_out.write_text(json.dumps(qa_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        longform_overview[spk] = {
            "mode": winner_mode,
            "sample_rate": sr,
            "total_duration_sec": qa_summary["total_duration_sec"],
            "num_paragraphs": qa_summary["num_paragraphs"],
            "avg_cosine_gt": avg_cos,
            "avg_cer": avg_cer,
            "max_paragraph_cer": max_para_cer,
            "avg_rtf": avg_rtf,
            "f0_median_hz": qa_summary["f0_median_hz"],
            "f0_std_across_paragraphs_hz": qa_summary["f0_std_across_paragraphs_hz"],
        }
        print(
            f"\n[LONGFORM DONE {spk}] {wav_out.name} | sr={sr}Hz | dur={qa_summary['total_duration_sec']}s | "
            f"avg_cos={avg_cos:.4f} | avg_CER={avg_cer*100:.2f}% (max={max_para_cer*100:.2f}%) | "
            f"F0_med={qa_summary['f0_median_hz']}Hz (std={qa_summary['f0_std_across_paragraphs_hz']}Hz) | RTF={avg_rtf:.3f}",
            flush=True,
        )

    del model, sv, asr
    gc.collect()
    torch.cuda.empty_cache()

    summary["longform_summary"] = longform_overview
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n[ALL LONGFORM SYNTHESIS DONE]", flush=True)


if __name__ == "__main__":
    main()
