#!/usr/bin/env python3
"""
VoxCPM2 统一生产级 48kHz 口播推理引擎 (infer_voxcpm2.py)

一套命令行同时支持：
  1. Full SFT 独立纯净 bf16 模型目录（--model-dir <model_bf16/>）
  2. VoxCPM2 底座 + LoRA 权重热加载（--model-dir <base> --lora-dir <best_val>）
  3. 底座 Zero-Shot 克隆（--model-dir <base> --ref-wav <ref.wav> [--ref-text "..."]）

支持三种推理模式及智能回退（--mode auto|ref|ultimate|pure）：
  - auto     : 【生产默认】必须提供 --ref-wav（9-12s 固定参考音）；若同时提供 --ref-text 则默认走 ultimate，
               开启 --enable-asr-qa 后若句首/段落 CER 超限自动无缝回退 ref 兜底；仅提供 --ref-wav 则走 ref。
  - ultimate : 传 prompt_wav_path + prompt_text + reference_wav_path（最强音色+语感+高频空气感锁定）
  - ref      : 仅传 reference_wav_path（结构隔离音色锚定，避免句首续写吞字）
  - pure     : 【仅限调试】完全免参考音盲读；LoRA 与 30-60 分钟 Full SFT 下均易发生基频与音色漂移，不推荐生产使用。

支持单句（--text）与多段长篇口播（--script）：
  - 自动中文标点规范化、数字/百分比/自定义读音词典（--lexicon-json）
  - 可选 Whisper-large-v3-turbo 反向 CER 质检门控 + WavLM-SV 声纹优选（Best-of-N）
  - 48kHz 广播级母带拼接（±4 dB 温和线性电平对齐、15ms 升余弦淡入淡出、原声房间底噪呼吸停顿）
  - 自动输出 48kHz WAV、时间轴 SRT 字幕及推理/QA 元数据 JSON
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    trim_edge_silence,
)


def load_lexicon(path: Optional[Path]) -> Optional[Dict[str, str]]:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"--lexicon-json must be a JSON object mapping src->dst: {path}")
    return {str(k): str(v) for k, v in data.items()}


def resolve_ref_text(ref_text: Optional[str], ref_text_file: Optional[Path], oralize: bool, lexicon: Optional[Dict[str, str]]) -> Optional[str]:
    raw = ref_text
    if raw is None and ref_text_file is not None:
        raw = ref_text_file.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    return oralize_for_tts(raw, lexicon) if oralize else raw.strip()


def resolve_initial_mode(requested_mode: str, ref_wav: Optional[str], ref_text: Optional[str], has_lora: bool) -> str:
    if requested_mode == "auto":
        if ref_wav and ref_text:
            return "ultimate"
        if ref_wav:
            return "ref"
        raise ValueError(
            "--mode auto requires --ref-wav (a fixed 9-12s reference WAV) for both LoRA and Full SFT "
            "to lock speaker timbre/F0 without drift. Pass --mode pure explicitly only for zero-ref debugging."
        )

    if requested_mode == "ref" and not ref_wav:
        raise ValueError("--mode ref requires --ref-wav")
    if requested_mode == "ultimate" and (not ref_wav or not ref_text):
        raise ValueError("--mode ultimate requires both --ref-wav and --ref-text (or --ref-text-file)")
    if requested_mode == "pure":
        print(
            "[WARN] Running in debug 'pure' (zero-ref) mode; both LoRA and 30-60min Full SFT tend to drift "
            "in pitch/timbre without a fixed 9-12s reference WAV. Use --mode auto with --ref-wav for production.",
            flush=True,
        )
    return requested_mode


def build_generate_kwargs(
    text: str,
    mode: str,
    ref_wav: Optional[str],
    ref_text: Optional[str],
    cfg_value: float,
    inference_timesteps: int,
    max_len: int,
    seed: int,
) -> dict:
    kwargs = dict(
        text=text,
        cfg_value=cfg_value,
        inference_timesteps=inference_timesteps,
        max_len=max_len,
        normalize=False,
        denoise=False,
        retry_badcase=True,
        retry_badcase_max_times=3,
        retry_badcase_ratio_threshold=6.0,
        seed=seed,
    )
    if mode == "ref":
        kwargs["reference_wav_path"] = ref_wav
    elif mode == "ultimate":
        kwargs["prompt_wav_path"] = ref_wav
        kwargs["prompt_text"] = ref_text
        kwargs["reference_wav_path"] = ref_wav
    return kwargs


def load_voxcpm2_model(
    model_dir: str,
    lora_dir: Optional[Path],
    voxcpm_repo: Optional[Path],
    device: str,
    optimize: bool,
):
    if voxcpm_repo is not None:
        sys.path.insert(0, str(voxcpm_repo.resolve() / "src"))
    from voxcpm.core import VoxCPM

    if lora_dir is not None:
        from voxcpm.model.voxcpm2 import LoRAConfig

        lora_path = lora_dir.resolve()
        cfg_json = lora_path / "lora_config.json"
        if not cfg_json.exists():
            raise FileNotFoundError(f"Missing lora_config.json inside --lora-dir: {lora_path}")
        lora_info = json.loads(cfg_json.read_text(encoding="utf-8"))
        lora_cfg = LoRAConfig(**lora_info["lora_config"])
        print(
            f"[Infer] Loading VoxCPM2 base ({model_dir}) + LoRA ({lora_path.name}, r={lora_cfg.r}, alpha={lora_cfg.alpha})...",
            flush=True,
        )
        model = VoxCPM.from_pretrained(
            hf_model_id=model_dir,
            load_denoiser=False,
            optimize=optimize,
            device=device,
            lora_config=lora_cfg,
            lora_weights_path=str(lora_path),
        )
        model.set_lora_enabled(True)
        model_kind = "lora"
    else:
        print(f"[Infer] Loading standalone VoxCPM2 model from {model_dir} (optimize={optimize})...", flush=True)
        model = VoxCPM.from_pretrained(
            hf_model_id=model_dir,
            load_denoiser=False,
            optimize=optimize,
            device=device,
        )
        model_kind = "full_sft_or_base"
    return model, model_kind


def synthesize_item(
    model,
    sr: int,
    item: dict,
    base_mode: str,
    allow_ref_fallback: bool,
    ref_wav: Optional[str],
    ref_text: Optional[str],
    sv: Optional[SpeakerVerifier],
    asr: Optional[BackAsrVerifier],
    sv_centroid: Optional[torch.Tensor],
    target_f0: float,
    prev_f0: Optional[float],
    cfg_value: float,
    inference_timesteps: int,
    max_len: int,
    base_seeds: List[int],
    retry_seeds: List[int],
    max_cer: float,
) -> Tuple[np.ndarray, dict, List[dict]]:
    text = item["tts_text"]
    units = max(1, int(item.get("units", len(text))))
    min_dur = max(1.5, units / 10.0)
    max_dur = max(8.0, units / 3.8)
    is_cuda = torch.cuda.is_available() and str(getattr(model.tts_model, "device", "cuda")).startswith("cuda")

    def _run_one(sd: int, eff_mode: str):
        gen_kwargs = build_generate_kwargs(
            text=text,
            mode=eff_mode,
            ref_wav=ref_wav,
            ref_text=ref_text,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            max_len=max_len,
            seed=sd,
        )
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        w = model.generate(**gen_kwargs)
        if is_cuda:
            torch.cuda.synchronize()
        gen_s = time.time() - t0
        w = np.asarray(w, dtype=np.float32).flatten()

        ac = measure_wav_acoustics(w, sr)
        cos = sv.cosine(w, sr, sv_centroid) if (sv is not None and sv_centroid is not None) else None
        hyp, cer = asr.transcribe_and_cer(w, sr, text) if asr is not None else (None, None)

        f0_hz = ac["f0_median_hz"]
        f0_dev_gt = abs(12.0 * math.log2(f0_hz / target_f0)) if (target_f0 > 0 and f0_hz > 0) else 0.0
        f0_jump_prev = abs(12.0 * math.log2(f0_hz / prev_f0)) if (prev_f0 and prev_f0 > 0 and f0_hz > 0) else 0.0

        dur_pen = 0.0
        if ac["duration_sec"] < min_dur:
            dur_pen = (min_dur - ac["duration_sec"]) * 0.025
        elif ac["duration_sec"] > max_dur:
            dur_pen = (ac["duration_sec"] - max_dur) * 0.025

        cer_val = cer if cer is not None else 0.0
        cer_pen = (0.12 * cer_val + (0.05 if cer_val > max_cer else 0.0)) if cer is not None else 0.0
        cos_val = cos if cos is not None else 1.0
        score = (
            cos_val
            - 0.003 * f0_dev_gt
            - 0.002 * f0_jump_prev
            - cer_pen
            - dur_pen
            - 0.0004 * ac["pitch_break_pct"]
        )

        meta = {
            "seed": sd,
            "effective_mode": eff_mode,
            "score": round(score, 5),
            "cosine_gt": round(cos, 4) if cos is not None else None,
            "cer": round(cer, 4) if cer is not None else None,
            "asr_hyp": hyp,
            "f0_hz": f0_hz,
            "f0_dev_st": round(f0_dev_gt, 2) if target_f0 > 0 else None,
            "f0_jump_prev_st": round(f0_jump_prev, 2) if prev_f0 else 0.0,
            "dur_s": ac["duration_sec"],
            "brk_pct": ac["pitch_break_pct"],
            "gen_s": round(gen_s, 2),
            "rtf": round(gen_s / max(ac["duration_sec"], 1e-6), 4),
        }
        return score, w, meta

    cands = [_run_one(sd, base_mode) for sd in base_seeds]
    cands.sort(key=lambda x: x[0], reverse=True)

    if asr is not None and cands[0][2]["cer"] is not None and cands[0][2]["cer"] > max_cer:
        for rsd in retry_seeds:
            cands.append(_run_one(rsd, base_mode))
            cands.sort(key=lambda x: x[0], reverse=True)
            if cands[0][2]["cer"] is not None and cands[0][2]["cer"] <= max_cer:
                break

        # Automatic onset-clipping safeguard: fall back from ultimate -> ref if CER still exceeds gate
        if (
            allow_ref_fallback
            and base_mode == "ultimate"
            and ref_wav
            and not any((c[2]["cer"] is not None and c[2]["cer"] <= max_cer) for c in cands)
        ):
            for rsd in base_seeds[:2]:
                cands.append(_run_one(rsd, "ref"))
                cands.sort(key=lambda x: x[0], reverse=True)
                if cands[0][2]["cer"] is not None and cands[0][2]["cer"] <= max_cer:
                    break

    if asr is not None:
        passing = [c for c in cands if c[2]["cer"] is not None and c[2]["cer"] <= max_cer]
        best = passing[0] if passing else cands[0]
    else:
        best = cands[0]

    return best[1], best[2], [c[2] for c in cands]


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 统一生产级 48kHz 推理脚本（支持 Full SFT / LoRA / Zero-Shot）")
    parser.add_argument("--voxcpm-repo", type=Path, default=None, help="可选：本地 OpenBMB/VoxCPM 源码仓库路径（未 pip install 时传入）")
    parser.add_argument("--model-dir", type=str, required=True, help="Full SFT model_bf16 目录、本地 VoxCPM2 底座目录，或 HF ID (openbmb/VoxCPM2)")
    parser.add_argument("--lora-dir", type=Path, default=None, help="可选：LoRA checkpoint 目录（含 lora_config.json 与 lora_weights.*）")
    parser.add_argument("--mode", choices=["auto", "pure", "ref", "ultimate"], default="auto", help="推理模式，默认 auto")
    parser.add_argument("--ref-wav", type=Path, default=None, help="可选：9-12s 48kHz 参考音 WAV（ref/ultimate 模式使用）")
    parser.add_argument("--ref-text", type=str, default=None, help="可选：参考音精确文本（ultimate 模式使用）")
    parser.add_argument("--ref-text-file", type=Path, default=None, help="可选：从文本文件读取参考音精确文本")

    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--text", type=str, help="单句合成文案")
    src_group.add_argument("--script", type=Path, help="多段长篇口播文本文件（按空行分段）")

    parser.add_argument("--output", type=Path, required=True, help="输出 48kHz WAV 文件路径")
    parser.add_argument("--write-srt", action="store_true", default=False, help="单句模式下也输出 .srt（--script 模式默认自动输出 .srt）")
    parser.add_argument("--save-paragraphs", action="store_true", default=False, help="长篇模式下保留每段独立 WAV")
    parser.add_argument("--lexicon-json", type=Path, default=None, help="可选：自定义口播读音替换表 JSON")
    parser.add_argument("--no-oralize", action="store_true", default=False, help="关闭自动标点与口播文本规范化")
    parser.add_argument("--min-units", type=int, default=50, help="长篇自然段落最小字数")
    parser.add_argument("--max-units", type=int, default=105, help="长篇自然段落最大字数")
    parser.add_argument("--room-tone", type=Path, default=None, help="可选：48kHz 原声房间底噪 WAV（用于长篇段间自然呼吸停顿）")
    parser.add_argument("--target-rms-db", type=float, default=-19.0, help="长篇段间线性响度对齐目标 (dBFS)")

    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--best-of", type=int, default=0, help="每段采样候选数；0=自动（开启 QA 时默认 3，否则 1）")
    parser.add_argument("--enable-asr-qa", action="store_true", default=False, help="开启 Whisper-large-v3-turbo 反向 CER 质检门控与自动重试")
    parser.add_argument("--enable-sv-qa", action="store_true", default=False, help="开启 WavLM-SV 声纹余弦优选")
    parser.add_argument("--max-cer", type=float, default=0.06, help="反向 CER 门控上限（默认 6%%）")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--gt-manifest", type=Path, default=None, help="可选：train.jsonl 路径，用于构建多样本 WavLM-SV 声纹中心（默认用 --ref-wav）")
    parser.add_argument("--target-f0-hz", type=float, default=0.0, help="可选：目标说话人中位基频 (Hz)；<=0 时自动从 --ref-wav 提取")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--optimize", action="store_true", default=False)
    args = parser.parse_args()

    lexicon = load_lexicon(args.lexicon_json)
    oralize = not args.no_oralize
    ref_wav_str = str(args.ref_wav.resolve()) if args.ref_wav is not None else None
    if ref_wav_str and not Path(ref_wav_str).exists():
        raise FileNotFoundError(f"Reference WAV not found: {ref_wav_str}")

    ref_text = resolve_ref_text(args.ref_text, args.ref_text_file, oralize=oralize, lexicon=lexicon)
    eff_mode = resolve_initial_mode(args.mode, ref_wav_str, ref_text, has_lora=(args.lora_dir is not None))
    allow_ref_fallback = (args.mode == "auto" and eff_mode == "ultimate")

    # Build synthesis plan
    if args.script is not None:
        raw_script = args.script.read_text(encoding="utf-8")
        if oralize:
            plan = plan_longform_paragraphs(raw_script, min_units=args.min_units, max_units=args.max_units, extra_lexicon=lexicon)
        else:
            raw_paras = [p.strip() for p in raw_script.strip().split("\n\n") if p.strip()]
            plan = [
                {
                    "index": i + 1,
                    "raw_text": p,
                    "tts_text": p,
                    "units": len(p),
                    "pause_after_type": "turn" if i < len(raw_paras) - 1 else "end",
                }
                for i, p in enumerate(raw_paras)
            ]
        is_longform = True
    else:
        raw_t = args.text.strip()
        tts_t = oralize_for_tts(raw_t, lexicon) if oralize else raw_t
        plan = [{"index": 1, "raw_text": raw_t, "tts_text": tts_t, "units": len(tts_t), "pause_after_type": "end"}]
        is_longform = False

    if not plan:
        raise ValueError("Input text/script produced 0 synthesis paragraphs.")

    # Resolve target F0 for QA scoring
    target_f0 = float(args.target_f0_hz)
    if target_f0 <= 0.0 and ref_wav_str:
        y_ref, sr_ref = sf.read(ref_wav_str, dtype="float32")
        if y_ref.ndim > 1:
            y_ref = y_ref.mean(axis=1)
        target_f0 = float(measure_wav_acoustics(y_ref, sr_ref)["f0_median_hz"])

    qa_active = args.enable_asr_qa or args.enable_sv_qa
    best_of = args.best_of if args.best_of > 0 else (3 if qa_active else 1)
    base_seeds = [args.seed, args.seed + 66, args.seed + 1984]
    while len(base_seeds) < best_of:
        base_seeds.append(args.seed + 100 * len(base_seeds))
    base_seeds = base_seeds[:best_of]
    retry_seeds = [args.seed + 777, args.seed + 1337, args.seed + 3141, args.seed + 5555]

    sv = None
    sv_centroid = None
    asr = None
    eval_device = "cuda:0" if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    if args.enable_sv_qa:
        if args.gt_manifest is None and not ref_wav_str:
            print("[WARN] --enable-sv-qa requires --gt-manifest or --ref-wav; disabling SV QA.", flush=True)
        else:
            sv = SpeakerVerifier(model_id=args.sv_model, device=eval_device)
            if args.gt_manifest is not None:
                sv_centroid = sv.build_gt_centroid(args.gt_manifest.resolve(), max_clips=24)
            else:
                y16, _ = librosa.load(ref_wav_str, sr=16000, mono=True)
                sv_centroid = sv.embed(y16, 16000)
    if args.enable_asr_qa:
        asr = BackAsrVerifier(model_id=args.asr_model, device=eval_device)

    model, model_kind = load_voxcpm2_model(
        model_dir=args.model_dir,
        lora_dir=args.lora_dir,
        voxcpm_repo=args.voxcpm_repo,
        device=args.device,
        optimize=args.optimize,
    )
    sr = int(model.tts_model.sample_rate)

    # Warm-up one tiny sentence for stable latency/RTF
    _ = model.generate(text="你好。", cfg_value=args.cfg_value, inference_timesteps=args.inference_timesteps, seed=args.seed)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize()

    out_wav = args.output.resolve()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    para_dir = out_wav.parent / f"{out_wav.stem}_paragraphs" if (is_longform and args.save_paragraphs) else None
    if para_dir is not None:
        para_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[VoxCPM2 Infer] kind={model_kind} | mode={eff_mode} (fallback={allow_ref_fallback}) | "
        f"sr={sr}Hz | paragraphs={len(plan)} | best_of={best_of} | asr_qa={args.enable_asr_qa} | sv_qa={sv is not None}",
        flush=True,
    )

    chosen_wavs: List[np.ndarray] = []
    qa_records: List[dict] = []
    prev_f0: Optional[float] = None
    t_total = time.time()

    for item in plan:
        p_idx = item["index"]
        w, win_meta, all_cands = synthesize_item(
            model=model,
            sr=sr,
            item=item,
            base_mode=eff_mode,
            allow_ref_fallback=allow_ref_fallback,
            ref_wav=ref_wav_str,
            ref_text=ref_text,
            sv=sv,
            asr=asr,
            sv_centroid=sv_centroid,
            target_f0=target_f0,
            prev_f0=prev_f0,
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
            max_len=args.max_len,
            base_seeds=base_seeds,
            retry_seeds=retry_seeds,
            max_cer=args.max_cer,
        )
        chosen_wavs.append(w)
        if win_meta["f0_hz"] > 0:
            prev_f0 = win_meta["f0_hz"]
        if para_dir is not None:
            sf.write(str(para_dir / f"para_{p_idx:02d}.wav"), w, sr, subtype="PCM_16")
        qa_records.append({"paragraph": p_idx, "raw_text": item["raw_text"], "tts_text": item["tts_text"], "winner": win_meta, "all_candidates": all_cands})

        cer_str = f"CER={win_meta['cer']*100:.2f}%" if win_meta["cer"] is not None else "CER=n/a"
        cos_str = f"cos={win_meta['cosine_gt']:.4f}" if win_meta["cosine_gt"] is not None else "cos=n/a"
        print(
            f"  [Para {p_idx:02d}/{len(plan)}] mode={win_meta['effective_mode']} seed={win_meta['seed']} (n={len(all_cands)}) | "
            f"{cos_str} | {cer_str} | F0={win_meta['f0_hz']}Hz | dur={win_meta['dur_s']}s | RTF={win_meta['rtf']:.3f}",
            flush=True,
        )

    if is_longform:
        if args.room_tone is not None and args.room_tone.exists():
            room_bed, _ = librosa.load(str(args.room_tone), sr=sr, mono=True)
        else:
            room_bed = np.zeros(0, dtype=np.float32)
        final_wav, timeline = stitch_longform_48k(
            chosen_wavs,
            plan,
            room_bed,
            sr=sr,
            target_rms_db=args.target_rms_db,
            seed=args.seed,
        )
    else:
        final_wav = trim_edge_silence(chosen_wavs[0].astype(np.float32), sr)
        pk = float(np.max(np.abs(final_wav))) if len(final_wav) else 0.0
        lim = 10.0 ** (-1.0 / 20.0)
        if pk > lim:
            final_wav = final_wav * (lim / pk)
        timeline = [
            {
                "index": 1,
                "start_sec": 0.0,
                "end_sec": round(len(final_wav) / sr, 3),
                "raw_text": plan[0]["raw_text"],
                "tts_text": plan[0]["tts_text"],
            }
        ]

    sf.write(str(out_wav), final_wav, sr, subtype="PCM_16")
    total_dur = round(len(final_wav) / sr, 2)
    wall_s = round(time.time() - t_total, 2)

    srt_out = None
    if is_longform or args.write_srt:
        srt_out = out_wav.with_suffix(".srt")
        srt_lines = [
            f"{t['index']}\n{format_srt_ts(t['start_sec'])} --> {format_srt_ts(t['end_sec'])}\n{t['raw_text']}\n"
            for t in timeline
        ]
        srt_out.write_text("\n".join(srt_lines), encoding="utf-8")

    cers = [r["winner"]["cer"] for r in qa_records if r["winner"]["cer"] is not None]
    coss = [r["winner"]["cosine_gt"] for r in qa_records if r["winner"]["cosine_gt"] is not None]
    f0s = [r["winner"]["f0_hz"] for r in qa_records if r["winner"]["f0_hz"] > 0]
    rtfs = [r["winner"]["rtf"] for r in qa_records]

    qa_report = {
        "model_dir": str(args.model_dir),
        "lora_dir": str(args.lora_dir.resolve()) if args.lora_dir is not None else None,
        "model_kind": model_kind,
        "requested_mode": args.mode,
        "base_mode": eff_mode,
        "ref_wav": ref_wav_str,
        "sample_rate": sr,
        "output_wav": str(out_wav),
        "output_srt": str(srt_out) if srt_out is not None else None,
        "num_paragraphs": len(plan),
        "total_duration_sec": total_dur,
        "wall_time_sec": wall_s,
        "avg_rtf": round(float(np.mean(rtfs)), 4) if rtfs else None,
        "avg_cosine_gt": round(float(np.mean(coss)), 4) if coss else None,
        "avg_cer": round(float(np.mean(cers)), 4) if cers else None,
        "max_paragraph_cer": round(float(max(cers)), 4) if cers else None,
        "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else None,
        "f0_std_across_paragraphs_hz": round(float(np.std(f0s)), 2) if f0s else None,
        "timeline": timeline,
        "paragraphs": qa_records,
    }
    qa_json = out_wav.with_name(f"{out_wav.stem}_qa.json")
    qa_json.write_text(json.dumps(qa_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[DONE] Saved {out_wav} ({total_dur}s @ {sr}Hz) in {wall_s}s | "
        f"avg_RTF={qa_report['avg_rtf']} | avg_CER={qa_report['avg_cer']} | avg_cos={qa_report['avg_cosine_gt']}\n"
        f"       QA report: {qa_json}" + (f"\n       Subtitles: {srt_out}" if srt_out else ""),
        flush=True,
    )

    del model, sv, asr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
