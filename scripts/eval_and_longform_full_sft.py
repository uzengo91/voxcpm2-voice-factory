#!/usr/bin/env python3
"""
VoxCPM2 Full SFT 全面评测（参考音模式短篇对比 + 最优 48kHz 长篇闭环评测）脚本 (eval_and_longform_full_sft.py)

直接在纯净 bf16 Full SFT 推理目录 (model_bf16/) 上执行：
  1. 短篇同题对比（test_prompts.json 中的 common & <speaker> persona，经 oralize_for_tts 规范化）：
     - full_sft_ref      : Full SFT + 仅 reference_wav_path（结构隔离参考音锚定）
     - full_sft_ultimate : Full SFT + prompt_wav + prompt_text + reference_wav（最强音色+语感锁定）
     - 默认跳过 full_sft_pure（30–60 分钟全参模型盲读易出现音高/语速漂移，无生产价值；如需消融调试可传 --include-pure）
     每种模式 Best-of-3（seeds=[42, 108, 2026]），评估 WavLM-SV 声纹余弦、Whisper-large-v3-turbo 反向 CER、F0 偏差与 RTF，
     导出短篇成品至 short_bench/<speaker>_{common,persona}_{mode}.wav。
  2. 长篇同题口播（--longform-script，闭环 CER <= 6% 门控 + 跨段 F0 连续性 + 48kHz 原声房间底噪无缝拼接）：
     - 默认仅生成综合得分最高的带参考音版本 <speaker>_longform_full_sft_best.{wav,srt} + *_qa.json（省 ~50% 长篇算力）
     - 仅在传入 --include-pure 时额外生成 <speaker>_longform_full_sft_pure.{wav,srt} 对照版
  3. 汇总全部指标（含语料、A100 训练、model_bf16 精确体积、短篇、长篇）至 full_sft_summary.json。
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
from typing import Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import oralize_for_tts, plan_longform_paragraphs
from voxcpm2_eval_utils import (
    BackAsrVerifier,
    SpeakerVerifier,
    format_srt_ts,
    measure_wav_acoustics,
    stitch_longform_48k,
)

DEFAULT_MODES = ["full_sft_ref", "full_sft_ultimate"]
ALL_MODES = ["full_sft_pure", "full_sft_ref", "full_sft_ultimate"]


def score_short_candidate(cos: float, f0_dev_st: float, cer: float, brk_pct: float) -> float:
    return cos - 0.004 * f0_dev_st - 0.12 * cer - 0.0005 * brk_pct


def run_longform_mode(
    speaker: str,
    model,
    sr: int,
    sv: SpeakerVerifier,
    asr: BackAsrVerifier,
    gt_centroid: torch.Tensor,
    plan: List[dict],
    mode: str,
    tag_name: str,
    ref_wav: str,
    ref_text: str,
    room_bed: np.ndarray,
    target_f0: float,
    longform_dir: Path,
    cfg_value: float,
    inference_timesteps: int,
    best_of: int,
    max_cer: float,
    seed: int,
    model_dir: Path,
) -> dict:
    base_seeds = [seed, seed + 66, seed + 1984][: max(1, best_of)]
    retry_seeds = [seed + 777, seed + 1337, seed + 3141, seed + 5555]

    para_dir = longform_dir / f"paragraphs_{tag_name}"
    para_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ [LongForm Full SFT: {tag_name}] mode={mode} | paras={len(plan)} | target_F0={target_f0}Hz ================",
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
            eff_mode = mode_override or mode
            gen_kwargs = dict(
                text=text,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
                max_len=2048,
                normalize=False,
                denoise=False,
                retry_badcase=True,
                retry_badcase_max_times=3,
                retry_badcase_ratio_threshold=6.0,
                seed=sd,
            )
            if eff_mode == "full_sft_ref":
                gen_kwargs["reference_wav_path"] = ref_wav
            elif eff_mode == "full_sft_ultimate":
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

            cer_gate_pen = 0.12 * cer + (0.05 if cer > max_cer else 0.0)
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

        if cands[0][3]["cer"] > max_cer:
            for rsd in retry_seeds:
                cand = _run_seed(rsd)
                cands.append(cand)
                cands.sort(key=lambda x: x[0], reverse=True)
                if cands[0][3]["cer"] <= max_cer:
                    break

        # Onset-clipping safeguard: if ultimate continuation still exceeds CER gate, fall back to ref mode
        if mode == "full_sft_ultimate" and not any(c[3]["cer"] <= max_cer for c in cands):
            for rsd in base_seeds[:2]:
                cand = _run_seed(rsd, mode_override="full_sft_ref")
                cands.append(cand)
                cands.sort(key=lambda x: x[0], reverse=True)
                if cands[0][3]["cer"] <= max_cer:
                    break

        passing = [c for c in cands if c[3]["cer"] <= max_cer]
        best = passing[0] if passing else cands[0]
        _, best_sd, best_w, best_meta = best

        chosen_wavs.append(best_w)
        if best_meta["f0_hz"] > 0:
            prev_f0 = best_meta["f0_hz"]

        sf.write(str(para_dir / f"para_{p_idx:02d}.wav"), best_w, sr, subtype="PCM_16")
        qa_records.append({"paragraph": p_idx, "winner": best_meta, "all_candidates": [c[3] for c in cands]})
        print(
            f"  [{tag_name} Para {p_idx:02d}/{len(plan)}] win_seed={best_sd} (n={len(cands)}) | "
            f"cos={best_meta['cosine_gt']:.4f} | F0={best_meta['f0_hz']}Hz "
            f"(dev={best_meta['f0_dev_st']:.2f}st, jump={best_meta['f0_jump_prev_st']:.2f}st) | "
            f"CER={best_meta['cer']*100:.2f}% | dur={best_meta['dur_s']}s | RTF={best_meta['rtf']:.3f}",
            flush=True,
        )

    final_wav, timeline = stitch_longform_48k(chosen_wavs, plan, room_bed, sr=sr, seed=seed)
    wav_out = longform_dir / f"{speaker}_longform_full_sft_{tag_name}.wav"
    sf.write(str(wav_out), final_wav, sr, subtype="PCM_16")

    srt_lines = [
        f"{t['index']}\n{format_srt_ts(t['start_sec'])} --> {format_srt_ts(t['end_sec'])}\n{t['raw_text']}\n"
        for t in timeline
    ]
    srt_out = longform_dir / f"{speaker}_longform_full_sft_{tag_name}.srt"
    srt_out.write_text("\n".join(srt_lines), encoding="utf-8")

    avg_cos = round(float(np.mean([r["winner"]["cosine_gt"] for r in qa_records])), 4)
    avg_cer = round(float(np.mean([r["winner"]["cer"] for r in qa_records])), 4)
    max_para_cer = round(float(max(r["winner"]["cer"] for r in qa_records)), 4)
    avg_rtf = round(float(np.mean([r["winner"]["rtf"] for r in qa_records])), 4)
    f0s = [r["winner"]["f0_hz"] for r in qa_records if r["winner"]["f0_hz"] > 0]

    qa_summary = {
        "speaker": speaker,
        "model": "openbmb/VoxCPM2-FullSFT-bf16",
        "model_dir": str(model_dir),
        "tag": tag_name,
        "mode": mode,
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
    qa_out = longform_dir / f"{speaker}_longform_full_sft_{tag_name}_qa.json"
    qa_out.write_text(json.dumps(qa_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[LONGFORM DONE {tag_name}] {wav_out.name} | mode={mode} | dur={qa_summary['total_duration_sec']}s | "
        f"avg_cos={avg_cos:.4f} | avg_CER={avg_cer*100:.2f}% (max={max_para_cer*100:.2f}%) | "
        f"F0_med={qa_summary['f0_median_hz']}Hz (std={qa_summary['f0_std_across_paragraphs_hz']}Hz) | RTF={avg_rtf:.3f}",
        flush=True,
    )
    return {
        "tag": tag_name,
        "mode": mode,
        "wav_file": wav_out.name,
        "srt_file": srt_out.name,
        "qa_file": qa_out.name,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="通用 VoxCPM2 Full SFT 短篇模式优选 + 最优 48kHz 长篇闭环评测（默认跳过 pure）")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--model-bf16-dir", type=Path, required=True)
    parser.add_argument("--curated-dir", type=Path, required=True)
    parser.add_argument("--train-report", type=Path, required=True)
    parser.add_argument("--test-prompts", type=Path, required=True)
    parser.add_argument("--longform-script", type=Path, default=None, help="长篇口播文本文件（未开启 --skip-longform 时必填）")
    parser.add_argument("--skip-longform", action="store_true", default=False, help="仅运行短篇对比评测，跳过长篇合成")
    parser.add_argument("--include-pure", action="store_true", default=False, help="调试用：额外评测 full_sft_pure（免参考音盲读），默认跳过以节省算力并避免音色漂移")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speaker", type=str, default=None, help="说话人 ID；默认从 curation_report.json 读取")
    parser.add_argument("--persona-prompt", type=str, default=None, help="可选：自定义人设测试文案（覆盖 test_prompts.json 中的 persona[speaker]）")
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=3)
    parser.add_argument("--max-cer", type=float, default=0.06)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 108, 2026])
    args = parser.parse_args()

    if not args.skip_longform and args.longform_script is None:
        parser.error("--longform-script is required unless --skip-longform is set")

    sys.path.insert(0, str(args.voxcpm_repo / "src"))
    from voxcpm.core import VoxCPM

    out_dir = args.output_dir.resolve()
    refs_dir = out_dir / "refs"
    short_dir = out_dir / "short_bench"
    cand_dir = out_dir / "short_candidates"
    longform_dir = out_dir / "longform"
    for d in (refs_dir, short_dir, cand_dir, longform_dir):
        d.mkdir(parents=True, exist_ok=True)

    curation_rep = json.loads((args.curated_dir / "curation_report.json").read_text(encoding="utf-8"))
    train_rep = json.loads(args.train_report.read_text(encoding="utf-8"))
    prompts = json.loads(args.test_prompts.read_text(encoding="utf-8"))

    speaker = args.speaker or str(curation_rep.get("speaker", "speaker"))
    ref_wav = curation_rep["best_ref_audio"]
    ref_text = oralize_for_tts(curation_rep["best_ref_text"])
    target_f0 = float(curation_rep["kept_f0_median_hz"])
    room_tone_path = Path(curation_rep["room_tone_wav"])
    ref_copy_rel = f"refs/{speaker}_full_sft_ref.wav"
    shutil.copy2(ref_wav, out_dir / ref_copy_rel)

    persona_map = prompts.get("persona", {}) if isinstance(prompts.get("persona"), dict) else {}
    persona_text = (
        args.persona_prompt
        or persona_map.get(speaker)
        or persona_map.get("default")
        or prompts["common"]
    )

    # Load evaluators + Full SFT bf16 model simultaneously (A100 80GB has massive headroom!)
    sv = SpeakerVerifier(model_id=args.sv_model, device="cuda:0")
    asr = BackAsrVerifier(model_id=args.asr_model, device="cuda:0")
    gt_centroid = sv.build_gt_centroid(Path(curation_rep["train_manifest"]), max_clips=24)

    print(f"[FullSFT Eval] Loading standalone bf16 Full SFT model from {args.model_bf16_dir} ...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = VoxCPM.from_pretrained(
        hf_model_id=str(args.model_bf16_dir.resolve()),
        load_denoiser=False,
        optimize=False,
        device="cuda",
    )
    sr = int(model.tts_model.sample_rate)
    assert sr == 48000, f"Expected 48000 Hz output, got {sr}"

    # Warm-up
    _ = model.generate(text="你好，这是一次预热。", cfg_value=args.cfg_value, inference_timesteps=args.inference_timesteps, seed=42)
    torch.cuda.synchronize()

    active_modes = ALL_MODES if args.include_pure else DEFAULT_MODES
    seeds = args.seeds[: max(1, args.best_of)]
    short_records: List[dict] = []

    print(f"\n================ [Phase 1: Short Benchmark ({speaker}) {len(active_modes)} Modes ({', '.join(active_modes)}) x 2 Prompts x Best-of-{len(seeds)}] ================", flush=True)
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
                if mode == "full_sft_ref":
                    gen_kwargs["reference_wav_path"] = ref_wav
                elif mode == "full_sft_ultimate":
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

                c_path = cand_dir / f"{speaker}_{kind}_{mode}_s{sd}.wav"
                sf.write(str(c_path), wav, sr, subtype="PCM_16")

                ac = measure_wav_acoustics(wav, sr)
                cos = sv.cosine(wav, sr, gt_centroid)
                hyp, cer = asr.transcribe_and_cer(wav, sr, tts_text)
                f0_dev_st = abs(12.0 * math.log2(ac["f0_median_hz"] / target_f0)) if ac["f0_median_hz"] > 0 else 9.9
                sc = score_short_candidate(cos, f0_dev_st, cer, ac["pitch_break_pct"])

                rec = {
                    "speaker": speaker,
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
                short_records.append(rec)
                print(
                    f"  [{mode}/{kind}/s{sd}] cos={cos:.4f} | CER={cer*100:.2f}% | "
                    f"F0={ac['f0_median_hz']}Hz (dev={f0_dev_st:.2f}st) | dur={dur_s:.2f}s | RTF={rtf:.3f} | sc={sc:.4f}",
                    flush=True,
                )

    mode_summary: Dict[str, dict] = {}
    for mode in active_modes:
        best_per_kind = {}
        for kind in ("common", "persona"):
            pool = [r for r in short_records if r["mode"] == mode and r["kind"] == kind]
            pool.sort(key=lambda x: x["score"], reverse=True)
            win = dict(pool[0])
            dst_wav = short_dir / f"{speaker}_{kind}_{mode}.wav"
            shutil.copy2(win["wav_path"], dst_wav)
            win["final_wav_path"] = str(dst_wav)
            best_per_kind[kind] = win

        mode_summary[mode] = {
            "avg_score": round(float(np.mean([best_per_kind[k]["score"] for k in ("common", "persona")])), 5),
            "avg_cosine_gt": round(float(np.mean([best_per_kind[k]["cosine_gt"] for k in ("common", "persona")])), 4),
            "avg_cer": round(float(np.mean([best_per_kind[k]["cer"] for k in ("common", "persona")])), 4),
            "avg_f0_dev_st": round(float(np.mean([best_per_kind[k]["f0_dev_st"] for k in ("common", "persona")])), 2),
            "avg_rtf": round(float(np.mean([best_per_kind[k]["rtf"] for k in ("common", "persona")])), 4),
            "best_common": best_per_kind["common"],
            "best_persona": best_per_kind["persona"],
        }
        ms = mode_summary[mode]
        print(
            f"  ==> [Mode {mode}] score={ms['avg_score']:.5f} | cos={ms['avg_cosine_gt']:.4f} | "
            f"CER={ms['avg_cer']*100:.2f}% | F0_dev={ms['avg_f0_dev_st']:.2f}st | RTF={ms['avg_rtf']:.3f}",
            flush=True,
        )

    passing_modes = [m for m in active_modes if mode_summary[m]["avg_cer"] <= 0.08] or active_modes
    winner_mode = max(passing_modes, key=lambda m: mode_summary[m]["avg_score"])

    # Determine best reference-guided mode for long-form production
    if winner_mode == "full_sft_pure":
        ref_modes = ["full_sft_ref", "full_sft_ultimate"]
        passing_ref = [m for m in ref_modes if mode_summary[m]["avg_cer"] <= 0.08] or ref_modes
        best_longform_mode = max(passing_ref, key=lambda m: mode_summary[m]["avg_score"])
        best_longform_note = "full_sft_pure ranked #1 on objective score; generated top reference-guided mode for production stability"
    else:
        best_longform_mode = winner_mode
        best_longform_note = f"Highest-scoring reference-guided mode ({winner_mode})"

    print(
        f"\n[WINNER MODE] overall_winner={winner_mode} | longform_best={best_longform_mode} | include_pure={args.include_pure}",
        flush=True,
    )

    # Phase 2: 48kHz Longform Production (best reference-guided mode by default; pure only if --include-pure)
    lf_pure = None
    lf_best = None
    if not args.skip_longform and args.longform_script is not None:
        raw_script = args.longform_script.read_text(encoding="utf-8")
        plan = plan_longform_paragraphs(raw_script, min_units=50, max_units=105)
        if room_tone_path.exists():
            room_bed, _ = librosa.load(str(room_tone_path), sr=sr, mono=True)
        else:
            room_bed = np.zeros(0, dtype=np.float32)

        if args.include_pure:
            lf_pure = run_longform_mode(
                speaker=speaker,
                model=model,
                sr=sr,
                sv=sv,
                asr=asr,
                gt_centroid=gt_centroid,
                plan=plan,
                mode="full_sft_pure",
                tag_name="pure",
                ref_wav=ref_wav,
                ref_text=ref_text,
                room_bed=room_bed,
                target_f0=target_f0,
                longform_dir=longform_dir,
                cfg_value=args.cfg_value,
                inference_timesteps=args.inference_timesteps,
                best_of=args.best_of,
                max_cer=args.max_cer,
                seed=args.seeds[0],
                model_dir=args.model_bf16_dir.resolve(),
            )

        lf_best = run_longform_mode(
            speaker=speaker,
            model=model,
            sr=sr,
            sv=sv,
            asr=asr,
            gt_centroid=gt_centroid,
            plan=plan,
            mode=best_longform_mode,
            tag_name="best",
            ref_wav=ref_wav,
            ref_text=ref_text,
            room_bed=room_bed,
            target_f0=target_f0,
            longform_dir=longform_dir,
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
            best_of=args.best_of,
            max_cer=args.max_cer,
            seed=args.seeds[0],
            model_dir=args.model_bf16_dir.resolve(),
        )

    peak_eval_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Exact model_bf16 size audit
    model_files = {}
    model_bytes = 0
    for p in sorted(args.model_bf16_dir.resolve().iterdir()):
        if p.is_file():
            sz = p.stat().st_size
            model_files[p.name] = sz
            model_bytes += sz

    summary = {
        "speaker": speaker,
        "experiment": "voxcpm2_full_sft",
        "model": "openbmb/VoxCPM2",
        "native_sample_rate": sr,
        "encoder_sample_rate": 16000,
        "peak_eval_vram_gb": peak_eval_vram_gb,
        "corpus": {
            "total_clean_vocals_minutes": curation_rep["total_clean_vocals_minutes"],
            "kept_minutes": curation_rep["kept_minutes"],
            "train_minutes": curation_rep["train_minutes"],
            "val_minutes": curation_rep["val_minutes"],
            "train_count": curation_rep["train_count"],
            "val_count": curation_rep["val_count"],
            "dropped_outliers": curation_rep["dropped_outliers"],
            "target_f0_hz": curation_rep["target_f0_hz"],
            "kept_f0_median_hz": curation_rep["kept_f0_median_hz"],
            "kept_sv_median_cos": curation_rep["kept_sv_median_cos"],
            "source_breakdown": curation_rep["source_breakdown"],
            "demucs_reports": curation_rep["demucs_reports"],
            "best_ref_audio": ref_copy_rel,
            "best_ref_text": ref_text,
        },
        "training": train_rep,
        "model_bf16": {
            "total_bytes": model_bytes,
            "total_gb": round(model_bytes / (1024 ** 3), 3),
            "files": model_files,
        },
        "short_benchmark": {
            "evaluated_modes": active_modes,
            "include_pure": args.include_pure,
            "winner_mode": winner_mode,
            "modes": mode_summary,
        },
        "longform": {
            "best_longform_mode": best_longform_mode,
            "best_longform_note": best_longform_note,
            "pure": lf_pure,
            "best": lf_best,
        },
    }
    summary_path = out_dir / "full_sft_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Clean intermediate candidate dirs to keep artifact packaging lean
    shutil.rmtree(cand_dir, ignore_errors=True)
    shutil.rmtree(longform_dir / "paragraphs_pure", ignore_errors=True)
    shutil.rmtree(longform_dir / "paragraphs_best", ignore_errors=True)

    del model, sv, asr
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[ALL FULL SFT EVAL & LONGFORM DONE] Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
