#!/usr/bin/env python3
"""
VoxCPM2 48kHz 全频带精洗与风格音区聚类数据集构建脚本 (curate_voxcpm2_dataset.py)

特性：
  1. 保留全频带无损高保真音频（48kHz mono PCM_16），与 VoxCPM2 原生 48kHz 输出对齐；
     同时按 Whisper 需求导出 16kHz 临时轨用于精准标点转写。
  2. 使用 openai/whisper-large-v3 生成完整全角中文标点整句切分（5.5–14.5s）。
  3. 支持按说话人自动聚类主音区（--gender auto）或使用内置通用音区预设与 SNR 过滤规则：
       - male_baritone : min_f0=120, max_f0=175, target_f0=133, drop_bottom_snr_pct=12
       - male_tenor    : min_f0=140, max_f0=210, target_f0=166, drop_bottom_snr_pct=12
       - female_alto   : min_f0=165, max_f0=255, target_f0=198, drop_bottom_snr_pct=15
  4. 挑选最具代表性的 9–12s 参考音 ref_audio (48kHz) + ref_text + 48kHz 原声房间底噪 (-58 dBFS)。
  5. 严格按 OpenBMB/VoxCPM 官方 voxcpm_finetune_lora.yaml 要求输出单说话人 JSONL 清单：
       {"audio": "/abs/path/seg.wav", "text": "...", "duration": 9.85}
     （单说话人 LoRA 不附带 ref_audio 字段，以便支持纯 LoRA 与 LoRA+参考音双推理模式对比。）
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import count_spoken_units, normalize_chinese_punctuation

OUTPUT_SR = 48000
PUNCT_RE = re.compile(r"[，。！？、；：]")

SPEAKER_PRESETS = {
    "male_baritone": {
        "min_f0_hz": 120.0,
        "max_f0_hz": 175.0,
        "target_f0_hz": 133.0,
        "max_f0_dev_st": 3.0,
        "drop_bottom_snr_pct": 12.0,
        "min_snr_db": 20.0,
    },
    "male_tenor": {
        "min_f0_hz": 140.0,
        "max_f0_hz": 210.0,
        "target_f0_hz": 166.0,
        "max_f0_dev_st": 3.0,
        "drop_bottom_snr_pct": 12.0,
        "min_snr_db": 20.0,
    },
    "female_alto": {
        "min_f0_hz": 165.0,
        "max_f0_hz": 255.0,
        "target_f0_hz": 198.0,
        "max_f0_dev_st": 3.0,
        "drop_bottom_snr_pct": 15.0,
        "min_snr_db": 20.0,
    },
}

GENDER_F0_BOUNDS = {
    "auto": (75.0, 320.0),
    "male": (85.0, 195.0),
    "female": (145.0, 290.0),
}


def resolve_speaker_preset(
    speaker: str,
    gender: str = "auto",
    min_f0_hz: float = 0.0,
    max_f0_hz: float = 0.0,
    target_f0_hz: float = 0.0,
) -> dict:
    if speaker in SPEAKER_PRESETS:
        preset = dict(SPEAKER_PRESETS[speaker])
        preset["auto_bounds"] = False
    else:
        lo, hi = GENDER_F0_BOUNDS.get(gender, GENDER_F0_BOUNDS["auto"])
        preset = {
            "min_f0_hz": lo,
            "max_f0_hz": hi,
            "target_f0_hz": 0.0,  # <= 0 means auto-detect median F0 from voiced clips
            "max_f0_dev_st": 3.0,
            "drop_bottom_snr_pct": 12.0,
            "min_snr_db": 18.0,
            "auto_bounds": (gender == "auto" and min_f0_hz <= 0 and max_f0_hz <= 0),
        }
    if min_f0_hz > 0:
        preset["min_f0_hz"] = float(min_f0_hz)
        preset["auto_bounds"] = False
    if max_f0_hz > 0:
        preset["max_f0_hz"] = float(max_f0_hz)
        preset["auto_bounds"] = False
    if target_f0_hz > 0:
        preset["target_f0_hz"] = float(target_f0_hz)
    return preset


@dataclass
class CuratedSegment:
    seg_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    units: int
    rate_ups: float
    punct_count: int
    snr_db: float
    f0_median_hz: float
    f0_dev_semitones: float
    f0_iqr_semitones: float
    speech_ratio: float
    dynamic_range_db: float
    clip_ratio: float
    score: float
    wav_path: str


def extract_wav(src: Path, dst: Path, sr: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-af",
            "aresample=resampler=soxr:precision=28",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        # Fallback if ffmpeg was built without libsoxr
        proc2 = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc2.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc2.stderr[-600:]}")


def load_whisper_model(model_id: str = "openai/whisper-large-v3"):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    print(f"[VoxCPM2 ASR] Loading {model_id} (CUDA bf16 + sdpa)...", flush=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0").eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def transcribe_punctuated_sentences(
    y16: np.ndarray,
    model,
    processor,
    window_sec: float = 28.0,
) -> List[Tuple[float, float, str]]:
    prompt_text = "以下是普通话口播视频的文字记录，请使用规范的简体中文和全角中文标点符号，包括逗号、句号、问号和感叹号。"
    prompt_ids = torch.tensor(
        processor.get_prompt_ids(prompt_text, return_tensors="np"),
        device="cuda:0",
    )

    sr = 16000
    total_dur = len(y16) / sr
    intervals = librosa.effects.split(y16, top_db=28, frame_length=1024, hop_length=256)
    windows: List[Tuple[float, float]] = []
    if len(intervals) == 0:
        windows = [(0.0, total_dur)]
    else:
        w_s, w_e = intervals[0][0] / sr, intervals[0][1] / sr
        for s_i, e_i in intervals[1:]:
            s, e = s_i / sr, e_i / sr
            if (e - w_s) <= window_sec:
                w_e = e
            else:
                windows.append((max(0.0, w_s - 0.15), min(total_dur, w_e + 0.15)))
                w_s, w_e = s, e
        windows.append((max(0.0, w_s - 0.15), min(total_dur, w_e + 0.15)))

    safe_windows: List[Tuple[float, float]] = []
    for s, e in windows:
        while (e - s) > 29.0:
            ws = int((s + 18.0) * sr)
            we = int(min(e, s + 28.0) * sr)
            rms = librosa.feature.rms(y=y16[ws:we], frame_length=1024, hop_length=256)[0]
            cut = (ws + int(np.argmin(rms)) * 256) / sr
            safe_windows.append((s, cut))
            s = cut
        if (e - s) >= 1.0:
            safe_windows.append((s, e))

    print(f"[VoxCPM2 ASR] Decoding {len(safe_windows)} acoustic windows...", flush=True)
    sentences: List[Tuple[float, float, str]] = []
    for ws, we in safe_windows:
        seg = y16[int(ws * sr): int(we * sr)]
        inputs = processor(seg, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to("cuda:0", dtype=torch.bfloat16)
        with torch.no_grad():
            pred_ids = model.generate(
                input_features,
                language="zh",
                task="transcribe",
                return_timestamps=True,
                prompt_ids=prompt_ids,
                num_beams=3,
                temperature=0.0,
            )
        decoded = processor.decode(pred_ids[0], skip_special_tokens=True, output_offsets=True)
        offsets = decoded.get("offsets") or [] if isinstance(decoded, dict) else []
        if offsets:
            for seg_o in offsets:
                ts_s, ts_e = seg_o["timestamp"]
                txt = normalize_chinese_punctuation(seg_o["text"])
                if ts_s is None or ts_e is None or not txt:
                    continue
                abs_s = max(0.0, ws + float(ts_s))
                abs_e = min(total_dur, ws + float(ts_e))
                if abs_e - abs_s >= 0.35 and count_spoken_units(txt) >= 2:
                    sentences.append((abs_s, abs_e, txt))
        else:
            txt = normalize_chinese_punctuation(decoded.get("text") or "")
            if txt:
                sentences.append((ws, we, txt))

    return sentences


def group_sentences(
    sentences: List[Tuple[float, float, str]],
    total_dur: float,
    min_sec: float = 5.5,
    max_sec: float = 14.5,
    pad_sec: float = 0.14,
) -> List[Tuple[float, float, str]]:
    paragraphs: List[Tuple[float, float, str]] = []
    cur_s, cur_e, cur_texts = None, None, []
    for s, e, txt in sentences:
        if cur_s is None:
            cur_s, cur_e, cur_texts = s, e, [txt]
            continue
        gap = s - cur_e
        if (e - cur_s) <= max_sec and gap <= 1.8:
            cur_e = e
            cur_texts.append(txt)
        else:
            if (cur_e - cur_s) >= min_sec:
                full_t = normalize_chinese_punctuation("".join(cur_texts))
                paragraphs.append((max(0.0, cur_s - pad_sec), min(total_dur, cur_e + pad_sec), full_t))
            cur_s, cur_e, cur_texts = s, e, [txt]
    if cur_s is not None and (cur_e - cur_s) >= min_sec:
        full_t = normalize_chinese_punctuation("".join(cur_texts))
        paragraphs.append((max(0.0, cur_s - pad_sec), min(total_dur, cur_e + pad_sec), full_t))
    return paragraphs


def measure_clip(y16: np.ndarray, sr: int, text: str) -> dict:
    eps = 1e-9
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    rms_db = 20.0 * np.log10(rms + eps)
    speech_lvl = float(np.percentile(rms_db, 85))
    noise_lvl = float(np.percentile(rms_db, 15))
    snr_db = max(0.0, speech_lvl - noise_lvl)
    thresh = speech_lvl - 22.0
    speech_ratio = float(np.mean(rms_db > thresh))
    voiced_rms = rms_db[rms_db > thresh]
    dyn_db = float(np.percentile(voiced_rms, 90) - np.percentile(voiced_rms, 25)) if len(voiced_rms) > 5 else 0.0
    clip_ratio = float(np.mean(np.abs(y16) >= 0.99))

    intervals = librosa.effects.split(y16, top_db=28, frame_length=1024, hop_length=256)
    speech_dur = sum((e - s) / sr for s, e in intervals) if len(intervals) else len(y16) / sr
    units = count_spoken_units(text)
    rate_ups = units / max(speech_dur, 0.5)

    f0 = librosa.yin(y16, fmin=65, fmax=420, sr=sr, frame_length=2048, hop_length=256)
    n = min(len(f0), len(rms_db))
    f0_v = f0[:n][rms_db[:n] > thresh]
    f0_v = f0_v[(f0_v > 70) & (f0_v < 400)]
    if len(f0_v) >= 10:
        f0_med = float(np.median(f0_v))
        st = 12.0 * np.log2(f0_v / f0_med)
        f0_iqr = float(np.percentile(st, 75) - np.percentile(st, 25))
    else:
        f0_med, f0_iqr = 0.0, 0.0

    return {
        "units": units,
        "rate_ups": round(rate_ups, 2),
        "snr_db": round(snr_db, 2),
        "f0_median_hz": round(f0_med, 1),
        "f0_iqr_semitones": round(f0_iqr, 2),
        "speech_ratio": round(speech_ratio, 3),
        "dynamic_range_db": round(dyn_db, 2),
        "clip_ratio": round(clip_ratio, 6),
    }


def extract_room_tone_sample(y48: np.ndarray, out_wav: Path, target_sec: float = 3.0) -> None:
    """从原声真实静音气口中采集 48kHz 房间底噪样本（-58 dBFS RMS），用于无死静音拼接。"""
    hop = 512
    frame_len = 2048
    rms = librosa.feature.rms(y=y48, frame_length=frame_len, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms + 1e-9)
    quiet_thresh = float(np.percentile(rms_db, 18))
    quiet_frames = np.where(rms_db <= quiet_thresh)[0]
    chunks = []
    for f in quiet_frames:
        s = f * hop
        e = min(len(y48), s + hop)
        if e - s == hop:
            chunks.append(y48[s:e])
        if len(chunks) * hop >= int(target_sec * OUTPUT_SR):
            break
    if chunks:
        bed = np.concatenate(chunks).astype(np.float32)
        cur_rms = float(np.sqrt(np.mean(bed ** 2))) + 1e-9
        target_rms = 10 ** (-58.0 / 20.0)
        bed = bed * min(1.0, target_rms / cur_rms)
    else:
        rng = np.random.default_rng(42)
        bed = rng.normal(0, 10 ** (-60.0 / 20.0), int(target_sec * OUTPUT_SR)).astype(np.float32)
    sf.write(str(out_wav), bed, OUTPUT_SR, subtype="PCM_16")


def curate_speaker(
    speaker: str,
    input_audio: Path,
    out_dir: Path,
    whisper_model,
    whisper_processor,
    min_sec: float = 5.5,
    max_sec: float = 14.5,
    val_count: int = 4,
    gender: str = "auto",
    min_f0_hz: float = 0.0,
    max_f0_hz: float = 0.0,
    target_f0_hz: float = 0.0,
) -> dict:
    preset = resolve_speaker_preset(
        speaker=speaker,
        gender=gender,
        min_f0_hz=min_f0_hz,
        max_f0_hz=max_f0_hz,
        target_f0_hz=target_f0_hz,
    )
    out_dir = out_dir.resolve()
    seg_dir = out_dir / "segments_48k"
    ref_dir = out_dir / "ref_candidates"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    wav48 = out_dir / "source_48k.wav"
    wav16 = out_dir / "source_16k.wav"
    extract_wav(input_audio, wav48, OUTPUT_SR)
    extract_wav(input_audio, wav16, 16000)

    y48, _ = sf.read(str(wav48), dtype="float32")
    y16, _ = sf.read(str(wav16), dtype="float32")
    total_dur = len(y48) / OUTPUT_SR
    extract_room_tone_sample(y48, out_dir / "room_tone_48k.wav")

    sentences = transcribe_punctuated_sentences(y16, whisper_model, whisper_processor)
    paragraphs = group_sentences(sentences, total_dur, min_sec=min_sec, max_sec=max_sec)
    print(f"[{speaker}] {len(sentences)} sentences -> {len(paragraphs)} candidate clips", flush=True)

    raw_items = []
    for idx, (s, e, txt) in enumerate(paragraphs, 1):
        seg_id = f"{speaker}_seg{idx:04d}"
        chunk48 = y48[int(s * OUTPUT_SR): int(e * OUTPUT_SR)].copy()
        chunk48 = chunk48 - float(np.mean(chunk48))
        pk = float(np.max(np.abs(chunk48))) if len(chunk48) else 0.0
        lim = 10 ** (-1.5 / 20.0)
        if pk > lim:
            chunk48 = chunk48 * (lim / pk)
        wpath = seg_dir / f"{seg_id}.wav"
        sf.write(str(wpath), chunk48, OUTPUT_SR, subtype="PCM_16")

        chunk16 = y16[int(s * 16000): int(e * 16000)].copy()
        m = measure_clip(chunk16, 16000, txt)
        raw_items.append((seg_id, s, e, txt, str(wpath), m))

    min_f0 = preset["min_f0_hz"]
    max_f0 = preset["max_f0_hz"]
    target_f0 = preset["target_f0_hz"]
    if target_f0 <= 0.0:
        valid_f0s = [
            m["f0_median_hz"] for *_, m in raw_items
            if min_f0 <= m["f0_median_hz"] <= max_f0 and m["snr_db"] >= 16.0
        ] or [m["f0_median_hz"] for *_, m in raw_items if m["f0_median_hz"] > 0]
        target_f0 = round(float(np.median(valid_f0s)), 1) if valid_f0s else 160.0
        if preset.get("auto_bounds"):
            min_f0 = max(75.0, round(target_f0 * (2.0 ** (-4.5 / 12.0)), 1))
            max_f0 = min(320.0, round(target_f0 * (2.0 ** (4.5 / 12.0)), 1))
        preset["target_f0_hz"] = target_f0
        preset["min_f0_hz"] = min_f0
        preset["max_f0_hz"] = max_f0
        print(f"[{speaker}] Auto-detected F0 cluster: target={target_f0}Hz, bounds=[{min_f0}, {max_f0}]Hz", flush=True)
    max_f0_dev_st = preset["max_f0_dev_st"]
    drop_snr_pct = preset["drop_bottom_snr_pct"]
    min_snr_db = preset["min_snr_db"]

    snrs = [m["snr_db"] for *_, m in raw_items]
    snr_floor = max(min_snr_db, float(np.percentile(snrs, drop_snr_pct))) if snrs else min_snr_db
    rates = [m["rate_ups"] for *_, m in raw_items if m["rate_ups"] > 0]
    rate_lo = float(np.percentile(rates, 5)) * 0.85 if rates else 2.0
    rate_hi = float(np.percentile(rates, 95)) * 1.15 if rates else 12.0

    segments: List[CuratedSegment] = []
    for seg_id, s, e, txt, wpath, m in raw_items:
        f0_dev = 12.0 * np.log2(m["f0_median_hz"] / target_f0) if m["f0_median_hz"] > 0 else 99.0
        snr_sc = min(35.0, max(0.0, (m["snr_db"] - 14.0) / 22.0 * 35.0))
        f0_prox_sc = 40.0 * max(0.0, 1.0 - abs(f0_dev) / 2.8)
        iqr_sc = 15.0 * max(0.0, 1.0 - abs(m["f0_iqr_semitones"] - 4.5) / 5.0)
        dur_sc = 10.0 * max(0.0, 1.0 - abs((e - s) - 10.5) / 5.5)
        score = round(max(0.0, min(100.0, snr_sc + f0_prox_sc + iqr_sc + dur_sc - m["clip_ratio"] * 2000)), 2)

        segments.append(
            CuratedSegment(
                seg_id=seg_id,
                start_sec=round(s, 2),
                end_sec=round(e, 2),
                duration_sec=round(e - s, 2),
                text=txt,
                units=m["units"],
                rate_ups=m["rate_ups"],
                punct_count=len(PUNCT_RE.findall(txt)),
                snr_db=m["snr_db"],
                f0_median_hz=m["f0_median_hz"],
                f0_dev_semitones=round(float(f0_dev), 2),
                f0_iqr_semitones=m["f0_iqr_semitones"],
                speech_ratio=m["speech_ratio"],
                dynamic_range_db=m["dynamic_range_db"],
                clip_ratio=m["clip_ratio"],
                score=score,
                wav_path=wpath,
            )
        )

    kept = [
        seg for seg in segments
        if min_f0 <= seg.f0_median_hz <= max_f0
        and abs(seg.f0_dev_semitones) <= max_f0_dev_st
        and seg.snr_db >= snr_floor
        and rate_lo <= seg.rate_ups <= rate_hi
        and seg.clip_ratio < 0.002
        and seg.punct_count >= 1
    ]
    if len(kept) < 18:
        kept = sorted(
            [s for s in segments if s.clip_ratio < 0.002 and s.units >= 12],
            key=lambda x: x.score,
            reverse=True,
        )[: max(22, int(len(segments) * 0.65))]

    ranked = sorted(kept, key=lambda x: x.score, reverse=True)
    # 挑出最具代表性的 9–12s 参考音（回退放宽到 8–13s）
    ref_pool = [
        s for s in ranked
        if 9.0 <= s.duration_sec <= 12.0 and abs(s.f0_dev_semitones) <= 1.2
    ] or [
        s for s in ranked
        if 8.0 <= s.duration_sec <= 12.8 and abs(s.f0_dev_semitones) <= 1.8
    ] or ranked

    for i, rseg in enumerate(ref_pool[:5], 1):
        shutil.copy2(rseg.wav_path, ref_dir / f"ref_top{i}_{rseg.seg_id}_score{rseg.score:.0f}.wav")

    best_ref = ref_pool[0]
    best_ref_path = str(out_dir / f"{speaker}_ref.wav")
    shutil.copy2(best_ref.wav_path, best_ref_path)
    (out_dir / "ref_text.txt").write_text(best_ref.text + "\n", encoding="utf-8")

    # 均匀划分验证集（不把 best_ref 放进 val）
    ordered_kept = sorted(kept, key=lambda x: x.seg_id)
    val_candidates = [s for s in ordered_kept if s.seg_id != best_ref.seg_id]
    step = max(1, len(val_candidates) // max(1, val_count))
    val_ids = {s.seg_id for s in val_candidates[::step][:val_count]}

    train_segs = [s for s in ordered_kept if s.seg_id not in val_ids]
    val_segs = [s for s in ordered_kept if s.seg_id in val_ids]

    # 官方 VoxCPM2 单说话人 LoRA JSONL 格式：{"audio": ..., "text": ..., "duration": ...}
    for fname, seg_list in [("train.jsonl", train_segs), ("val.jsonl", val_segs)]:
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for seg in seg_list:
                f.write(
                    json.dumps(
                        {
                            "audio": seg.wav_path,
                            "text": seg.text,
                            "duration": round(float(seg.duration_sec), 3),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    # 清理大体积临时全长音频，保留精洗片段、ref 和 room_tone
    wav48.unlink(missing_ok=True)
    wav16.unlink(missing_ok=True)

    kept_f0s = [s.f0_median_hz for s in kept if s.f0_median_hz > 0]
    report = {
        "speaker": speaker,
        "output_sample_rate": OUTPUT_SR,
        "preset": preset,
        "target_f0_hz": round(target_f0, 1),
        "snr_filter_floor_db": round(snr_floor, 2),
        "total_paragraphs": len(segments),
        "kept_paragraphs": len(kept),
        "train_count": len(train_segs),
        "val_count": len(val_segs),
        "dropped_outliers": len(segments) - len(kept),
        "kept_minutes": round(sum(s.duration_sec for s in kept) / 60.0, 2),
        "kept_f0_median_hz": round(float(np.median(kept_f0s)), 1) if kept_f0s else target_f0,
        "avg_punct_per_clip": round(float(np.mean([s.punct_count for s in kept])), 1),
        "best_ref_audio": best_ref_path,
        "best_ref_text": best_ref.text,
        "best_ref_metrics": asdict(best_ref),
        "room_tone_wav": str(out_dir / "room_tone_48k.wav"),
        "train_manifest": str(out_dir / "train.jsonl"),
        "val_manifest": str(out_dir / "val.jsonl"),
    }
    (out_dir / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{speaker} CURATE DONE] target_F0={target_f0:.1f}Hz | kept_F0={report['kept_f0_median_hz']}Hz | "
        f"train={len(train_segs)}, val={len(val_segs)}, dropped={report['dropped_outliers']} ({report['kept_minutes']}m) | "
        f"ref={best_ref.seg_id} (dur={best_ref.duration_sec}s, F0={best_ref.f0_median_hz}Hz, dev={best_ref.f0_dev_semitones:+.2f}st)",
        flush=True,
    )
    print(f"  Ref text: {best_ref.text}", flush=True)
    return report


def _find_speaker_audio(input_dir: Path, spk: str) -> Path:
    candidates = [
        input_dir / f"{spk}_10min_clean_vocals.flac",
        input_dir / f"{spk}_10min_clean_vocals.wav",
        input_dir / f"{spk}_clean_vocals.flac",
        input_dir / f"{spk}_clean_vocals.wav",
        input_dir / f"{spk}.flac",
        input_dir / f"{spk}.wav",
        input_dir / f"{spk}.m4a",
        input_dir / f"{spk}.mp3",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Missing source audio for '{spk}' in {input_dir}. "
        f"Expected one of: {', '.join(p.name for p in candidates[:6])} (or pass --input-audio directly)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="通用 48kHz VoxCPM2 LoRA 数据集精洗与音区聚类脚本")
    parser.add_argument("--input-dir", type=Path, default=None, help="包含 {spk}_10min_clean_vocals.{flac,wav} 或 {spk}.{wav,flac} 的目录")
    parser.add_argument("--input-audio", type=Path, default=None, help="单说话人模式：直接指定任意单条干净音频路径")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--speakers", nargs="+", default=["speaker_a"])
    parser.add_argument("--asr-model", type=str, default="openai/whisper-large-v3")
    parser.add_argument("--min-sec", type=float, default=5.5)
    parser.add_argument("--max-sec", type=float, default=14.5)
    parser.add_argument("--val-count", type=int, default=4)
    parser.add_argument("--gender", choices=["auto", "male", "female"], default="auto", help="新说话人先验音区，auto 将自动聚类主音区")
    parser.add_argument("--min-f0-hz", type=float, default=0.0, help="可选手动覆写最小基频 (Hz)")
    parser.add_argument("--max-f0-hz", type=float, default=0.0, help="可选手动覆写最大基频 (Hz)")
    parser.add_argument("--target-f0-hz", type=float, default=0.0, help="可选手动覆写目标基频 (Hz)，<=0 为自动中位数")
    args = parser.parse_args()

    if args.input_audio is None and args.input_dir is None:
        parser.error("Must specify either --input-dir or --input-audio")
    if args.input_audio is not None and len(args.speakers) != 1:
        parser.error("--input-audio requires exactly one speaker name in --speakers")

    whisper_model, whisper_processor = load_whisper_model(args.asr_model)
    summary = {}
    try:
        for spk in args.speakers:
            src = args.input_audio if args.input_audio is not None else _find_speaker_audio(args.input_dir, spk)
            if not src.exists():
                raise FileNotFoundError(f"Missing source audio for {spk}: {src}")
            summary[spk] = curate_speaker(
                speaker=spk,
                input_audio=src,
                out_dir=args.output_root / spk,
                whisper_model=whisper_model,
                whisper_processor=whisper_processor,
                min_sec=args.min_sec,
                max_sec=args.max_sec,
                val_count=args.val_count,
                gender=args.gender,
                min_f0_hz=args.min_f0_hz,
                max_f0_hz=args.max_f0_hz,
                target_f0_hz=args.target_f0_hz,
            )
    finally:
        del whisper_model
        gc.collect()
        torch.cuda.empty_cache()

    (args.output_root / "curation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[ALL SPEAKERS CURATED]", flush=True)


if __name__ == "__main__":
    main()
