#!/usr/bin/env python3
"""
VoxCPM2 Full SFT 多集语料 GPU 人声分离与 48kHz 精洗管线 (prepare_full_sft_corpus.py)

全流程：
  1. 统一处理已有干净人声 (00_existing_10min) 与新采集的原始音轨 (raw_extra/*)：
     - 对所有 raw_extra 原始音轨在 A100 CUDA 上运行 Demucs htdemucs_ft 去除 BGM，仅保留 vocals。
     - 对所有 clean_vocals 统一执行 65Hz 2 阶高通 + 纯线性 -18.0 LUFS 归一化（零动态压缩、-1.0 dBFS 峰值保护），
       重采样输出为 48,000 Hz mono pcm_s16le WAV。
  2. 使用本地 openai/whisper-large-v3 (CUDA bf16 + sdpa) 对每条音轨执行全角中文标点整句切分（5.5–14.5s），
     支持按文件缓存转写结果，避免重复推理。
  3. 风格音区 + SNR + 语速 + WavLM-SV 跨集声纹一致性联合过滤：
     - 支持按 --gender 或自动检测说话人中位基频与主音区，剔除低 SNR、残余 BGM、极短/异常语速及非本人串台/广告/新闻插播段。
  4. 按来源分层抽样产出留出验证集 (val.jsonl) + 训练集 (train.jsonl) +
     精选 9–12s 参考音 (<speaker>_ref.wav + ref_text.txt) + 48kHz 原声房间底噪 (room_tone_48k.wav)。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch

from oral_text_normalizer import count_spoken_units, normalize_chinese_punctuation
from voxcpm2_eval_utils import SpeakerVerifier

OUTPUT_SR = 48000
AUDIO_EXTS = {".wav", ".flac", ".webm", ".m4a", ".opus", ".mp3", ".mp4", ".mkv", ".ogg", ".aac"}
PUNCT_RE = re.compile(r"[，。！？、；：]")
HALLUCINATION_RE = re.compile(r"(字幕由|请不吝点赞|订阅我的频道|感谢收看|Amara\.org|Subtitles by)", re.IGNORECASE)
GENDER_F0_BOUNDS = {
    "auto": (75.0, 320.0),
    "male": (85.0, 195.0),
    "female": (145.0, 290.0),
}


@dataclass
class CuratedSegment:
    seg_id: str
    source_name: str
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
    sv_cosine: float
    score: float
    wav_path: str


def run_ffmpeg(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({' '.join(cmd[:8])}...): {proc.stderr[-800:]}")


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def decode_to_wav(src: Path, dst: Path, sr: int, channels: int = 1, highpass_hz: Optional[int] = None, fmt: str = "pcm_s16le") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if highpass_hz:
        filters.append(f"highpass=f={highpass_hz}:poles=2")
    filters.append("aresample=resampler=soxr:precision=28")
    af = ",".join(filters)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sr), "-af", af, "-c:a", fmt, str(dst)]
    try:
        run_ffmpeg(cmd)
    except RuntimeError:
        filters_fb = [f"highpass=f={highpass_hz}:poles=2"] if highpass_hz else []
        cmd_fb = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sr)]
        if filters_fb:
            cmd_fb += ["-af", ",".join(filters_fb)]
        cmd_fb += ["-c:a", fmt, str(dst)]
        run_ffmpeg(cmd_fb)


def normalize_track_48k_linear(src_wav: Path, dst_wav: Path, target_lufs: float = -18.0, peak_ceiling_db: float = -1.0) -> dict:
    """统一 65Hz 高通 + 48kHz 高精度重采样 + 纯线性 -18 LUFS 归一化（零动态压缩、零削波）。"""
    tmp_f32 = dst_wav.with_suffix(".tmp_f32.wav")
    decode_to_wav(src_wav, tmp_f32, sr=OUTPUT_SR, channels=1, highpass_hz=65, fmt="pcm_f32le")
    y, sr = sf.read(str(tmp_f32), dtype="float32")
    tmp_f32.unlink(missing_ok=True)

    y = np.asarray(y, dtype=np.float32).flatten()
    if len(y) == 0:
        raise ValueError(f"Empty audio after decode: {src_wav}")

    # Remove DC offset
    y = y - float(np.mean(y))
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    orig_lufs = float(meter.integrated_loudness(y.astype(np.float64)))
    if math.isfinite(orig_lufs) and orig_lufs > -60.0:
        gain_db = target_lufs - orig_lufs
        y = y * float(10.0 ** (gain_db / 20.0))
    else:
        gain_db = 0.0

    # Linear peak guard (no dynamic compression)
    peak = float(np.max(np.abs(y)))
    ceiling = float(10.0 ** (peak_ceiling_db / 20.0))
    peak_scaled = False
    if peak > ceiling:
        y = y * (ceiling / peak)
        peak_scaled = True

    final_lufs = float(meter.integrated_loudness(y.astype(np.float64)))
    final_peak_db = float(20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-9)))
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), y, sr, subtype="PCM_16")
    return {
        "file": dst_wav.name,
        "duration_sec": round(len(y) / sr, 2),
        "orig_lufs": round(orig_lufs, 2) if math.isfinite(orig_lufs) else None,
        "applied_gain_db": round(gain_db, 2),
        "peak_guarded": peak_scaled,
        "final_lufs": round(final_lufs, 2) if math.isfinite(final_lufs) else None,
        "final_peak_dbfs": round(final_peak_db, 2),
    }


def separate_raw_tracks_gpu(
    raw_dir: Path,
    clean_dir: Path,
    demucs_model_name: str = "htdemucs_ft",
    shifts: int = 1,
    chunk_sec: float = 360.0,
    overlap_sec: float = 4.0,
) -> List[dict]:
    """在 A100 CUDA 上用 Demucs htdemucs_ft 批量分离 raw_extra 原始音轨，仅留纯净人声并做 48kHz 统一精整。"""
    if not raw_dir.exists():
        return []
    raw_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith(".")
    )
    if not raw_files:
        print(f"[Demucs] No raw audio files found in {raw_dir}", flush=True)
        return []

    assert torch.cuda.is_available(), "CUDA GPU is required for fast Demucs separation!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    print(
        f"[Demucs] Loading {demucs_model_name} on {torch.cuda.get_device_name(0)} "
        f"for {len(raw_files)} tracks...",
        flush=True,
    )
    model = get_model(demucs_model_name)
    model.cuda().eval()
    demucs_sr = int(model.samplerate)
    vocals_idx = model.sources.index("vocals")

    reports = []
    try:
        for idx, raw_path in enumerate(raw_files, 1):
            stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", raw_path.stem).strip("_")
            out_wav = clean_dir / f"{idx:02d}_{stem}_vocals_48k.wav"
            if out_wav.exists() and out_wav.stat().st_size > 100_000:
                dur = probe_duration(out_wav)
                print(f"[Demucs] Reusing existing separated vocals: {out_wav.name} ({dur/60:.2f}m)", flush=True)
                reports.append({"source": raw_path.name, "output": out_wav.name, "duration_sec": round(dur, 2), "cached": True})
                continue

            t0 = time.time()
            tmp_stereo = clean_dir / f".tmp_{idx:02d}_stereo44k.wav"
            decode_to_wav(raw_path, tmp_stereo, sr=demucs_sr, channels=2, highpass_hz=None, fmt="pcm_f32le")
            wav_np, _ = sf.read(str(tmp_stereo), dtype="float32", always_2d=True)
            tmp_stereo.unlink(missing_ok=True)
            # shape: (2, N)
            wav_np = wav_np.T
            n_samples = wav_np.shape[1]
            track_dur = n_samples / demucs_sr

            chunk_samples = int(chunk_sec * demucs_sr)
            overlap_samples = int(overlap_sec * demucs_sr)
            vocals_out = np.zeros(n_samples, dtype=np.float32)
            weight_out = np.zeros(n_samples, dtype=np.float32)

            start = 0
            while start < n_samples:
                end = min(n_samples, start + chunk_samples)
                seg = wav_np[:, start:end]
                # Normalize per chunk like Demucs CLI to stabilize separation
                ref = seg.mean(axis=0)
                ref_mean = float(ref.mean())
                ref_std = float(ref.std()) + 1e-8
                seg_norm = (seg - ref_mean) / ref_std

                seg_t = torch.from_numpy(seg_norm).unsqueeze(0).to("cuda", non_blocking=True)
                with torch.inference_mode():
                    est = apply_model(
                        model,
                        seg_t,
                        device="cuda",
                        shifts=shifts,
                        split=True,
                        overlap=0.25,
                        progress=False,
                    )
                voc_stereo = est[0, vocals_idx].float().cpu().numpy() * ref_std + ref_mean
                voc_mono = voc_stereo.mean(axis=0).astype(np.float32)
                del seg_t, est

                L = len(voc_mono)
                w = np.ones(L, dtype=np.float32)
                if start > 0:
                    fade = min(overlap_samples, L // 2)
                    w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if end < n_samples:
                    fade = min(overlap_samples, L // 2)
                    w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

                vocals_out[start:end] += voc_mono * w
                weight_out[start:end] += w
                if end >= n_samples:
                    break
                start = end - overlap_samples

            vocals_out /= np.maximum(weight_out, 1e-6)
            tmp_voc = clean_dir / f".tmp_{idx:02d}_vocals44k.wav"
            sf.write(str(tmp_voc), vocals_out, demucs_sr, subtype="PCM_32")
            norm_info = normalize_track_48k_linear(tmp_voc, out_wav, target_lufs=-18.0, peak_ceiling_db=-1.0)
            tmp_voc.unlink(missing_ok=True)
            elapsed = time.time() - t0
            speed_x = track_dur / max(elapsed, 0.1)
            print(
                f"[Demucs GPU] {raw_path.name} ({track_dur/60:.2f}m) -> {out_wav.name} in {elapsed:.1f}s "
                f"({speed_x:.1f}x realtime) | LUFS={norm_info['final_lufs']} peak={norm_info['final_peak_dbfs']}dBFS",
                flush=True,
            )
            reports.append(
                {
                    "source": raw_path.name,
                    "output": out_wav.name,
                    "duration_sec": round(track_dur, 2),
                    "demucs_sec": round(elapsed, 2),
                    "speed_x": round(speed_x, 2),
                    "norm": norm_info,
                }
            )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return reports


def load_whisper_model(model_path: str):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    print(f"[FullSFT ASR] Loading {model_path} (CUDA bf16 + sdpa)...", flush=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0").eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def transcribe_punctuated_sentences(
    y16: np.ndarray,
    model,
    processor,
    window_sec: float = 28.0,
    batch_size: int = 16,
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

    def _decode_item(pred_seq, ws: float, we: float) -> List[Tuple[float, float, str]]:
        # transformers 5.24.1 verified single-item decode with output_offsets=True
        decoded = processor.decode(pred_seq, skip_special_tokens=True, output_offsets=True)
        offsets = decoded.get("offsets") or [] if isinstance(decoded, dict) else []
        out_s: List[Tuple[float, float, str]] = []
        if offsets:
            for seg_o in offsets:
                ts_s, ts_e = seg_o["timestamp"]
                txt = normalize_chinese_punctuation(seg_o["text"])
                if ts_s is None or ts_e is None or not txt:
                    continue
                abs_s = max(0.0, ws + float(ts_s))
                abs_e = min(total_dur, ws + float(ts_e))
                if abs_e - abs_s >= 0.35 and count_spoken_units(txt) >= 2:
                    out_s.append((abs_s, abs_e, txt))
        else:
            txt = normalize_chinese_punctuation((decoded.get("text") if isinstance(decoded, dict) else str(decoded)) or "")
            if txt:
                out_s.append((ws, we, txt))
        return out_s

    sentences: List[Tuple[float, float, str]] = []
    for b_start in range(0, len(safe_windows), batch_size):
        chunk_wins = safe_windows[b_start : b_start + batch_size]
        segs = [y16[int(ws * sr): int(we * sr)] for ws, we in chunk_wins]
        inputs = processor(segs, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to("cuda:0", dtype=torch.bfloat16)
        with torch.inference_mode():
            pred_ids = model.generate(
                input_features,
                language="zh",
                task="transcribe",
                return_timestamps=True,
                prompt_ids=prompt_ids,
                num_beams=1,
                temperature=0.0,
                condition_on_prev_tokens=False,
            )
        for row_idx, (ws, we) in enumerate(chunk_wins):
            sentences.extend(_decode_item(pred_ids[row_idx], ws, we))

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


def has_whisper_repetition(text: str) -> bool:
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)
    if len(clean) < 16:
        return False
    # Reject 3x repeated 4+ char substring (classic Whisper hallucination)
    if re.search(r"(.{4,16})\1\1", clean):
        return True
    if HALLUCINATION_RE.search(text):
        return True
    return False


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


def stratified_val_selection(kept: List[CuratedSegment], best_ref_id: str, val_count: int) -> set:
    """按来源音轨分层均匀抽取 val_count 条留出验证集（排除 best_ref）。"""
    by_src: Dict[str, List[CuratedSegment]] = {}
    for seg in sorted(kept, key=lambda x: x.seg_id):
        if seg.seg_id == best_ref_id:
            continue
        by_src.setdefault(seg.source_name, []).append(seg)

    sources = sorted(by_src.keys())
    if not sources:
        return set()

    # Round-robin proportional allocation across sources
    total_avail = sum(len(v) for v in by_src.values())
    alloc = {src: 0 for src in sources}
    rem = min(val_count, total_avail)
    # First guarantee at least 1 from each source if possible
    for src in sources:
        if rem > 0 and len(by_src[src]) > 0:
            alloc[src] += 1
            rem -= 1
    # Distribute remaining proportionally by clip count
    while rem > 0:
        progressed = False
        for src in sorted(sources, key=lambda s: len(by_src[s]) - alloc[s], reverse=True):
            if rem > 0 and alloc[src] < len(by_src[src]):
                alloc[src] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    val_ids = set()
    for src, k in alloc.items():
        if k <= 0:
            continue
        arr = by_src[src]
        # Pick evenly spaced indices from the interior of each track
        idxs = np.linspace(0, len(arr) - 1, num=k + 2, dtype=int)[1:-1]
        for idx in idxs:
            val_ids.add(arr[int(idx)].seg_id)
    return val_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="通用 VoxCPM2 Full SFT 多集 GPU 去 BGM + 48kHz 精洗管线")
    parser.add_argument("--speaker", type=str, default="speaker", help="目标说话人 ID（用于文件命名与报告标识）")
    parser.add_argument("--existing-clean", type=Path, default=None, help="可选：已有干净基准人声 (.flac/.wav)，若不传则全部来自 --raw-extra-dir")
    parser.add_argument("--raw-extra-dir", type=Path, default=None, help="可选：新采集原始音轨目录（将运行 GPU Demucs 去 BGM）")
    parser.add_argument("--clean-vocals-dir", type=Path, required=True, help="统一 48kHz 干净人声输出目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="精洗数据集输出目录")
    parser.add_argument("--whisper-model", type=str, default="openai/whisper-large-v3")
    parser.add_argument("--sv-model", type=str, default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--demucs-model", type=str, default="htdemucs_ft")
    parser.add_argument("--demucs-shifts", type=int, default=1)
    parser.add_argument("--min-sec", type=float, default=5.5)
    parser.add_argument("--max-sec", type=float, default=14.5)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument("--gender", choices=["auto", "male", "female"], default="auto", help="说话人音区先验，auto 将自动检测中位基频并收敛主音区")
    parser.add_argument("--target-f0-hz", type=float, default=0.0, help="目标中位基频 (Hz)；<=0 表示自动从高 SNR 片段中位数检测")
    parser.add_argument("--min-f0-hz", type=float, default=0.0, help="最小允许基频 (Hz)；<=0 表示按 gender/自动主音区设定")
    parser.add_argument("--max-f0-hz", type=float, default=0.0, help="最大允许基频 (Hz)；<=0 表示按 gender/自动主音区设定")
    parser.add_argument("--min-sv-cos", type=float, default=0.88)
    parser.add_argument("--max-kept-minutes", type=float, default=40.0, help="清洗后上限时长(分钟)，超限时按质量分择优截断；<=0 不截断")
    parser.add_argument("--skip-separation", action="store_true", default=False)
    parser.add_argument("--precache-existing-only", action="store_true", default=False,
                        help="仅预解码与缓存 --existing-clean 的 Whisper 转写（等待新素材期间零空等）")
    args = parser.parse_args()

    speaker_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", args.speaker.strip()).strip("_") or "speaker"

    clean_dir = args.clean_vocals_dir.resolve()
    out_dir = args.output_dir.resolve()
    cache_dir = out_dir / "asr_cache"
    seg_dir = out_dir / "segments_48k"
    ref_dir = out_dir / "ref_candidates"
    for d in (clean_dir, out_dir, cache_dir, seg_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Step 1: Normalize optional existing clean vocals to 48kHz -18 LUFS linear
    existing_wav = clean_dir / "00_existing_10min.wav"
    existing_norm = None
    if args.existing_clean is not None:
        if not existing_wav.exists():
            print(f"[Prep] Normalizing existing clean vocals -> {existing_wav.name} ...", flush=True)
            existing_norm = normalize_track_48k_linear(args.existing_clean, existing_wav, target_lufs=-18.0, peak_ceiling_db=-1.0)
            print(f"[Prep] Existing clean vocals ready: {existing_norm}", flush=True)
        else:
            existing_norm = {"file": existing_wav.name, "duration_sec": round(probe_duration(existing_wav), 2), "cached": True}

    # Step 2: GPU Demucs separation on raw_extra tracks (unless precache-only or skip-separation)
    demucs_reports = []
    if args.raw_extra_dir is not None and not args.precache_existing_only and not args.skip_separation:
        demucs_reports = separate_raw_tracks_gpu(
            args.raw_extra_dir,
            clean_dir,
            demucs_model_name=args.demucs_model,
            shifts=args.demucs_shifts,
        )

    # Discover all 48kHz clean vocal tracks
    if args.precache_existing_only:
        if not existing_wav.exists():
            raise FileNotFoundError("--precache-existing-only requires --existing-clean (or existing 00_existing_10min.wav)")
        vocal_tracks = [existing_wav]
    else:
        vocal_tracks = sorted(
            p for p in clean_dir.glob("*.wav")
            if not p.name.startswith(".") and p.stat().st_size > 100_000
        )
    if not vocal_tracks:
        raise RuntimeError(
            f"No 48kHz clean vocal tracks found in {clean_dir}. "
            "Provide --existing-clean and/or --raw-extra-dir (or pre-populated WAVs with --skip-separation)."
        )
    print(f"\n[Curate:{speaker_slug}] Total clean 48kHz vocal tracks: {len(vocal_tracks)}", flush=True)
    for vt in vocal_tracks:
        print(f"  - {vt.name}: {probe_duration(vt)/60.0:.2f} min", flush=True)

    # Step 3: Whisper-large-v3 punctuated transcription (with per-track JSON cache)
    need_asr = [vt for vt in vocal_tracks if not (cache_dir / f"{vt.stem}.sentences.json").exists()]
    if need_asr:
        whisper_model, whisper_processor = load_whisper_model(args.whisper_model)
        try:
            for vt in need_asr:
                t0 = time.time()
                tmp16 = cache_dir / f".tmp_{vt.stem}_16k.wav"
                decode_to_wav(vt, tmp16, sr=16000, channels=1, highpass_hz=None, fmt="pcm_s16le")
                y16, _ = sf.read(str(tmp16), dtype="float32")
                tmp16.unlink(missing_ok=True)
                sentences = transcribe_punctuated_sentences(y16, whisper_model, whisper_processor)
                cache_file = cache_dir / f"{vt.stem}.sentences.json"
                cache_file.write_text(
                    json.dumps(
                        {"track": vt.name, "duration_sec": round(len(y16) / 16000.0, 2), "sentences": sentences},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(
                    f"[ASR] {vt.name}: {len(sentences)} sentences in {time.time()-t0:.1f}s",
                    flush=True,
                )
        finally:
            del whisper_model, whisper_processor
            gc.collect()
            torch.cuda.empty_cache()

    if args.precache_existing_only:
        print("[Precache] Existing 10min decoded & ASR-cached. Exiting early as requested.", flush=True)
        return

    # Extract 48kHz room tone from verified studio track (fallback to first clean track if no existing_clean)
    room_src = existing_wav if existing_wav.exists() else vocal_tracks[0]
    y48_base, _ = sf.read(str(room_src), dtype="float32")
    extract_room_tone_sample(y48_base, out_dir / "room_tone_48k.wav")
    del y48_base

    # Step 4: Slice candidate 48kHz clips across all tracks & measure acoustics
    # Clean old segments to ensure fresh numbering
    if seg_dir.exists():
        shutil.rmtree(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    raw_items = []
    source_stats: Dict[str, dict] = {}
    global_idx = 0

    for vt in vocal_tracks:
        cache_data = json.loads((cache_dir / f"{vt.stem}.sentences.json").read_text(encoding="utf-8"))
        sentences = [(float(s), float(e), str(t)) for s, e, t in cache_data["sentences"]]
        y48, _ = sf.read(str(vt), dtype="float32")
        total_dur = len(y48) / OUTPUT_SR
        tmp16 = cache_dir / f".tmp_{vt.stem}_16k.wav"
        decode_to_wav(vt, tmp16, sr=16000, channels=1, highpass_hz=None, fmt="pcm_s16le")
        y16, _ = sf.read(str(tmp16), dtype="float32")
        tmp16.unlink(missing_ok=True)

        paragraphs = group_sentences(sentences, total_dur, min_sec=args.min_sec, max_sec=args.max_sec)
        source_stats[vt.stem] = {
            "file": vt.name,
            "duration_min": round(total_dur / 60.0, 2),
            "sentences": len(sentences),
            "candidate_clips": len(paragraphs),
        }
        print(f"[Slice] {vt.name} ({total_dur/60:.2f}m): {len(sentences)} sents -> {len(paragraphs)} candidate clips", flush=True)

        for s, e, txt in paragraphs:
            if has_whisper_repetition(txt):
                continue
            global_idx += 1
            seg_id = f"{speaker_slug}_s{global_idx:04d}"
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
            raw_items.append((seg_id, vt.stem, s, e, txt, str(wpath), m))

    # Step 5: Speaker identity verification (WavLM-SV against studio anchor or top-SNR centroid)
    sv = SpeakerVerifier(model_id=args.sv_model, device="cuda:0")
    try:
        anchor_items = [it for it in raw_items if it[1] == "00_existing_10min" and it[6]["snr_db"] >= 20.0]
        if len(anchor_items) >= 5:
            anchor_strategy = "existing_clean_anchor"
            anchor_selected = anchor_items[:: max(1, len(anchor_items) // 20)][:20]
        else:
            anchor_strategy = "top_snr_self_centroid"
            high_snr = sorted(
                [it for it in raw_items if it[6]["snr_db"] >= 18.0 and it[6]["speech_ratio"] >= 0.50],
                key=lambda x: x[6]["snr_db"],
                reverse=True,
            ) or sorted(raw_items, key=lambda x: x[6]["snr_db"], reverse=True)
            anchor_selected = high_snr[:20]
        print(f"[SV] Anchor strategy={anchor_strategy} ({len(anchor_selected)} clips)", flush=True)

        anchor_embs = []
        for it in anchor_selected:
            y16, _ = librosa.load(it[5], sr=16000, mono=True)
            anchor_embs.append(sv.embed(y16, 16000))
        anchor_centroid = torch.nn.functional.normalize(torch.cat(anchor_embs, dim=0).mean(dim=0, keepdim=True), dim=-1)

        sv_scores: Dict[str, float] = {}
        for seg_id, src_name, s, e, txt, wpath, m in raw_items:
            y16, _ = librosa.load(wpath, sr=16000, mono=True)
            sv_scores[seg_id] = round(sv.cosine(y16, 16000, anchor_centroid), 4)
    finally:
        del sv
        gc.collect()
        torch.cuda.empty_cache()

    # Step 6: Adaptive multi-track acoustic + pitch + SNR + speaker-identity filtering
    snrs = [m["snr_db"] for *_, m in raw_items]
    rates = [m["rate_ups"] for *_, m in raw_items if m["rate_ups"] > 0]
    rate_lo = max(2.2, float(np.percentile(rates, 3)) * 0.85) if rates else 2.2
    rate_hi = min(10.5, float(np.percentile(rates, 97)) * 1.15) if rates else 10.5

    g_lo, g_hi = GENDER_F0_BOUNDS.get(args.gender, GENDER_F0_BOUNDS["auto"])
    min_f0_hz = float(args.min_f0_hz) if args.min_f0_hz > 0 else g_lo
    max_f0_hz = float(args.max_f0_hz) if args.max_f0_hz > 0 else g_hi
    if args.target_f0_hz > 0:
        target_f0 = float(args.target_f0_hz)
    else:
        voiced_f0s = [
            m["f0_median_hz"] for seg_id, *_, m in raw_items
            if min_f0_hz <= m["f0_median_hz"] <= max_f0_hz
            and m["snr_db"] >= 16.0
            and sv_scores[seg_id] >= max(0.85, args.min_sv_cos - 0.02)
        ] or [m["f0_median_hz"] for *_, m in raw_items if m["f0_median_hz"] > 0]
        target_f0 = round(float(np.median(voiced_f0s)), 1) if voiced_f0s else 160.0
        if args.gender == "auto" and args.min_f0_hz <= 0 and args.max_f0_hz <= 0:
            min_f0_hz = max(75.0, round(target_f0 * (2.0 ** (-4.5 / 12.0)), 1))
            max_f0_hz = min(320.0, round(target_f0 * (2.0 ** (4.5 / 12.0)), 1))
        print(f"[F0] Auto-detected speaker pitch cluster: target={target_f0}Hz, bounds=[{min_f0_hz}, {max_f0_hz}]Hz", flush=True)
    segments: List[CuratedSegment] = []
    for seg_id, src_name, s, e, txt, wpath, m in raw_items:
        f0_dev = 12.0 * math.log2(m["f0_median_hz"] / target_f0) if m["f0_median_hz"] > 0 else 99.0
        sv_cos = sv_scores[seg_id]
        snr_sc = min(30.0, max(0.0, (m["snr_db"] - 14.0) / 22.0 * 30.0))
        f0_prox_sc = 32.0 * max(0.0, 1.0 - abs(f0_dev) / 3.0)
        sv_sc = 18.0 * max(0.0, min(1.0, (sv_cos - 0.86) / 0.12))
        iqr_sc = 10.0 * max(0.0, 1.0 - abs(m["f0_iqr_semitones"] - 4.8) / 5.0)
        dur_sc = 10.0 * max(0.0, 1.0 - abs((e - s) - 10.2) / 5.5)
        score = round(max(0.0, min(100.0, snr_sc + f0_prox_sc + sv_sc + iqr_sc + dur_sc - m["clip_ratio"] * 2000)), 2)

        segments.append(
            CuratedSegment(
                seg_id=seg_id,
                source_name=src_name,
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
                sv_cosine=sv_cos,
                score=score,
                wav_path=wpath,
            )
        )

    def _filter_with(max_f0_dev_st: float, drop_snr_pct: float, min_snr_db: float, min_sv: float) -> Tuple[List[CuratedSegment], float]:
        floor = max(min_snr_db, float(np.percentile(snrs, drop_snr_pct))) if snrs else min_snr_db
        out = [
            seg for seg in segments
            if min_f0_hz <= seg.f0_median_hz <= max_f0_hz
            and abs(seg.f0_dev_semitones) <= max_f0_dev_st
            and seg.snr_db >= floor
            and seg.speech_ratio >= 0.45
            and rate_lo <= seg.rate_ups <= rate_hi
            and seg.clip_ratio < 0.002
            and seg.punct_count >= 1
            and seg.sv_cosine >= min_sv
        ]
        return out, floor

    # Strict pass first; gently relax SNR/F0-dev only if total kept < 29 min (never outside speaker F0 bounds or SV<0.86)
    kept, snr_floor = _filter_with(max_f0_dev_st=3.2, drop_snr_pct=12.0, min_snr_db=18.0, min_sv=args.min_sv_cos)
    kept_min = sum(s.duration_sec for s in kept) / 60.0
    if kept_min < 29.0:
        kept2, snr_floor2 = _filter_with(max_f0_dev_st=3.8, drop_snr_pct=8.0, min_snr_db=16.5, min_sv=max(0.86, args.min_sv_cos - 0.02))
        if sum(s.duration_sec for s in kept2) > sum(s.duration_sec for s in kept):
            kept, snr_floor = kept2, snr_floor2
            kept_min = sum(s.duration_sec for s in kept) / 60.0

    # Cap if unexpectedly huge (>max_kept_minutes) by keeping top-scoring clips up to target window
    if args.max_kept_minutes > 0 and kept_min > args.max_kept_minutes:
        cap_target = max(15.0, args.max_kept_minutes - 1.5)
        kept = sorted(kept, key=lambda x: x.score, reverse=True)
        trimmed, acc_s = [], 0.0
        for seg in kept:
            if acc_s / 60.0 >= cap_target:
                break
            trimmed.append(seg)
            acc_s += seg.duration_sec
        kept = sorted(trimmed, key=lambda x: x.seg_id)
        kept_min = acc_s / 60.0

    # Remove dropped segment WAVs to keep disk clean
    kept_ids = {s.seg_id for s in kept}
    for seg in segments:
        if seg.seg_id not in kept_ids:
            Path(seg.wav_path).unlink(missing_ok=True)

    # Pick best 9–12s reference clip
    ranked = sorted(kept, key=lambda x: x.score, reverse=True)
    ref_pool = [
        s for s in ranked
        if 9.0 <= s.duration_sec <= 12.0 and abs(s.f0_dev_semitones) <= 1.2 and s.sv_cosine >= 0.95
    ] or [
        s for s in ranked
        if 8.5 <= s.duration_sec <= 12.5 and abs(s.f0_dev_semitones) <= 1.8
    ] or ranked

    for i, rseg in enumerate(ref_pool[:5], 1):
        shutil.copy2(rseg.wav_path, ref_dir / f"ref_top{i}_{rseg.seg_id}_score{rseg.score:.0f}.wav")

    best_ref = ref_pool[0]
    best_ref_path = str(out_dir / f"{speaker_slug}_ref.wav")
    shutil.copy2(best_ref.wav_path, best_ref_path)
    (out_dir / "ref_text.txt").write_text(best_ref.text + "\n", encoding="utf-8")

    # Stratified 8-sample validation split across all source tracks
    ordered_kept = sorted(kept, key=lambda x: x.seg_id)
    val_ids = stratified_val_selection(ordered_kept, best_ref.seg_id, args.val_count)
    train_segs = [s for s in ordered_kept if s.seg_id not in val_ids]
    val_segs = [s for s in ordered_kept if s.seg_id in val_ids]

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

    # Per-source kept breakdown
    for src_stem, info in source_stats.items():
        s_all = [s for s in segments if s.source_name == src_stem]
        s_kept = [s for s in kept if s.source_name == src_stem]
        s_val = [s for s in val_segs if s.source_name == src_stem]
        info["kept_clips"] = len(s_kept)
        info["val_clips"] = len(s_val)
        info["kept_minutes"] = round(sum(s.duration_sec for s in s_kept) / 60.0, 2)
        info["median_sv_cos"] = round(float(np.median([s.sv_cosine for s in s_all])), 4) if s_all else 0.0
        info["median_f0_hz"] = round(float(np.median([s.f0_median_hz for s in s_kept])), 1) if s_kept else 0.0
        info["median_snr_db"] = round(float(np.median([s.snr_db for s in s_kept])), 1) if s_kept else 0.0

    kept_f0s = [s.f0_median_hz for s in kept if s.f0_median_hz > 0]
    total_raw_min = round(sum(v["duration_min"] for v in source_stats.values()), 2)
    train_min = round(sum(s.duration_sec for s in train_segs) / 60.0, 2)
    val_min = round(sum(s.duration_sec for s in val_segs) / 60.0, 2)

    report = {
        "speaker": speaker_slug,
        "output_sample_rate": OUTPUT_SR,
        "demucs_model": args.demucs_model,
        "anchor_strategy": anchor_strategy,
        "existing_norm": existing_norm,
        "demucs_reports": demucs_reports,
        "source_breakdown": source_stats,
        "total_clean_vocals_minutes": total_raw_min,
        "target_f0_hz": round(target_f0, 1),
        "f0_bounds_hz": [min_f0_hz, max_f0_hz],
        "snr_filter_floor_db": round(snr_floor, 2),
        "min_sv_cosine": args.min_sv_cos,
        "total_candidates": len(segments),
        "kept_paragraphs": len(kept),
        "train_count": len(train_segs),
        "val_count": len(val_segs),
        "dropped_outliers": len(segments) - len(kept),
        "kept_minutes": round(kept_min, 2),
        "train_minutes": train_min,
        "val_minutes": val_min,
        "kept_f0_median_hz": round(float(np.median(kept_f0s)), 1) if kept_f0s else target_f0,
        "kept_sv_median_cos": round(float(np.median([s.sv_cosine for s in kept])), 4) if kept else 0.0,
        "avg_punct_per_clip": round(float(np.mean([s.punct_count for s in kept])), 1) if kept else 0.0,
        "best_ref_audio": best_ref_path,
        "best_ref_text": best_ref.text,
        "best_ref_metrics": asdict(best_ref),
        "room_tone_wav": str(out_dir / "room_tone_48k.wav"),
        "train_manifest": str(out_dir / "train.jsonl"),
        "val_manifest": str(out_dir / "val.jsonl"),
    }
    (out_dir / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[FULL-SFT CURATE DONE] raw={total_raw_min}m -> kept={report['kept_minutes']}m "
        f"(train={len(train_segs)} clips / {train_min}m, val={len(val_segs)} clips / {val_min}m, "
        f"dropped={report['dropped_outliers']}) | kept_F0={report['kept_f0_median_hz']}Hz | "
        f"median_SV={report['kept_sv_median_cos']}\n"
        f"  Ref: {best_ref.seg_id} ({best_ref.source_name}, dur={best_ref.duration_sec}s, "
        f"F0={best_ref.f0_median_hz}Hz, SV={best_ref.sv_cosine}) | {best_ref.text}",
        flush=True,
    )
    for src_stem, info in source_stats.items():
        print(
            f"  Source {src_stem}: raw={info['duration_min']}m -> kept={info['kept_clips']} ({info['kept_minutes']}m, "
            f"val={info['val_clips']}) | F0={info['median_f0_hz']}Hz | SNR={info['median_snr_db']}dB | SV={info['median_sv_cos']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
