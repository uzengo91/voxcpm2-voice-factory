#!/usr/bin/env python3
"""
VoxCPM2 零样本基线（Before）推理与评测脚本 (run_voxcpm2_zero_shot.py)

使用 openbmb/VoxCPM2 底座的 Ultimate Cloning 模式：
  prompt_wav_path + prompt_text + reference_wav_path
对 test_prompts.json 中的 common 和三位博主 persona 文案（经 oralize_for_tts 规范化）
生成 6 条 48kHz 零样本基线 WAV，并记录 RTF、WavLM-SV 声纹余弦、Whisper 反向 CER 与 F0 指标。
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

import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import oralize_for_tts
from voxcpm2_eval_utils import (
    BackAsrVerifier,
    SpeakerVerifier,
    measure_wav_acoustics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 Zero-Shot Ultimate Cloning Baseline")
    parser.add_argument("--voxcpm-repo", type=Path, required=True)
    parser.add_argument("--pretrained-dir", type=Path, required=True)
    parser.add_argument("--curated-root", type=Path, required=True)
    parser.add_argument("--test-prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", default=["speaker_a"])
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimize", action="store_true", default=False)
    args = parser.parse_args()

    sys.path.insert(0, str(args.voxcpm_repo / "src"))
    from voxcpm.core import VoxCPM

    out_dir = args.output_dir.resolve()
    before_dir = out_dir / "before_zero_shot"
    refs_dir = out_dir / "refs"
    before_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(args.test_prompts.read_text(encoding="utf-8"))
    curation_meta = {}
    for spk in args.speakers:
        rep = json.loads((args.curated_root / spk / "curation_report.json").read_text(encoding="utf-8"))
        curation_meta[spk] = rep
        shutil.copy2(rep["best_ref_audio"], refs_dir / f"{spk}_ref.wav")

    print(f"[ZeroShot] Loading VoxCPM2 from {args.pretrained_dir} (optimize={args.optimize})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = VoxCPM.from_pretrained(
        hf_model_id=str(args.pretrained_dir),
        load_denoiser=False,
        optimize=args.optimize,
        device="cuda",
    )
    sr = int(model.tts_model.sample_rate)
    print(f"[ZeroShot] VoxCPM2 loaded | native output sample_rate={sr} Hz", flush=True)

    # Warm-up one short generation if not already warmed up so RTF reflects steady-state
    _ = model.generate(text="你好，这是一次推理预热。", cfg_value=args.cfg_value, inference_timesteps=args.inference_timesteps, seed=args.seed)
    torch.cuda.synchronize()

    generated_records = []
    persona_map = prompts.get("persona", {}) if isinstance(prompts.get("persona"), dict) else {}
    for spk in args.speakers:
        rep = curation_meta[spk]
        ref_wav = rep["best_ref_audio"]
        ref_text = rep["best_ref_text"]
        persona_text = persona_map.get(spk) or persona_map.get("default") or prompts["common"]

        for kind, raw_text in [("common", prompts["common"]), ("persona", persona_text)]:
            tts_text = oralize_for_tts(raw_text)
            torch.cuda.synchronize()
            t0 = time.time()
            wav = model.generate(
                text=tts_text,
                prompt_wav_path=ref_wav,
                prompt_text=ref_text,
                reference_wav_path=ref_wav,
                cfg_value=args.cfg_value,
                inference_timesteps=args.inference_timesteps,
                max_len=2048,
                normalize=False,
                denoise=False,
                retry_badcase=True,
                retry_badcase_max_times=3,
                retry_badcase_ratio_threshold=6.0,
                seed=args.seed,
            )
            torch.cuda.synchronize()
            gen_s = time.time() - t0
            wav = np.asarray(wav, dtype=np.float32).flatten()
            dur_s = len(wav) / sr
            rtf = gen_s / max(dur_s, 1e-6)

            out_wav = before_dir / f"{spk}_{kind}_before.wav"
            sf.write(str(out_wav), wav, sr, subtype="PCM_16")
            print(
                f"  [Before/{spk}/{kind}] dur={dur_s:.2f}s | gen={gen_s:.2f}s | RTF={rtf:.3f} -> {out_wav.name}",
                flush=True,
            )
            generated_records.append(
                {
                    "speaker": spk,
                    "kind": kind,
                    "raw_text": raw_text,
                    "tts_text": tts_text,
                    "wav_path": str(out_wav),
                    "sample_rate": sr,
                    "duration_sec": round(dur_s, 2),
                    "gen_sec": round(gen_s, 2),
                    "rtf": round(rtf, 4),
                    "seed": args.seed,
                    "mode": "zero_shot_ultimate",
                }
            )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Objective evaluation: WavLM-SV cosine + Whisper-large-v3-turbo CER + F0 acoustics
    sv = SpeakerVerifier(model_id=args.sv_model, device="cuda:0")
    asr = BackAsrVerifier(model_id=args.asr_model, device="cuda:0")

    centroids = {
        spk: sv.build_gt_centroid(Path(curation_meta[spk]["train_manifest"]))
        for spk in args.speakers
    }

    for rec in generated_records:
        spk = rec["speaker"]
        y, file_sr = sf.read(rec["wav_path"], dtype="float32")
        ac = measure_wav_acoustics(y, file_sr)
        cos = sv.cosine(y, file_sr, centroids[spk])
        hyp, cer = asr.transcribe_and_cer(y, file_sr, rec["tts_text"])
        target_f0 = curation_meta[spk]["kept_f0_median_hz"]
        f0_dev_st = abs(12.0 * math.log2(ac["f0_median_hz"] / target_f0)) if ac["f0_median_hz"] > 0 else 9.9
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
                "rms_db": ac["rms_db"],
            }
        )
        print(
            f"  [Eval Before/{spk}/{rec['kind']}] cos={rec['cosine_gt']:.4f} | CER={rec['cer']*100:.2f}% | "
            f"F0={rec['f0_median_hz']}Hz (dev={rec['f0_dev_st']:.2f}st) | RTF={rec['rtf']:.3f}",
            flush=True,
        )

    del sv, asr
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "model": "openbmb/VoxCPM2",
        "mode": "zero_shot_ultimate",
        "native_sample_rate": sr,
        "peak_infer_vram_gb": peak_vram_gb,
        "cfg_value": args.cfg_value,
        "inference_timesteps": args.inference_timesteps,
        "avg_rtf": round(float(np.mean([r["rtf"] for r in generated_records])), 4),
        "avg_cosine_gt": round(float(np.mean([r["cosine_gt"] for r in generated_records])), 4),
        "avg_cer": round(float(np.mean([r["cer"] for r in generated_records])), 4),
        "records": generated_records,
    }
    out_json = out_dir / "zero_shot_baseline.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[ZERO-SHOT BASELINE DONE] sr={sr}Hz | peak_vram={peak_vram_gb}GB | "
        f"avg_cos={summary['avg_cosine_gt']:.4f} | avg_CER={summary['avg_cer']*100:.2f}% | avg_RTF={summary['avg_rtf']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
