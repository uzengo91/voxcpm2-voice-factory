#!/usr/bin/env python3
"""
VoxCPM2 通用声学评测、反向 ASR CER 质检、WavLM-SV 声纹相似度与 48kHz 广播级拼接工具
(voxcpm2_eval_utils.py)
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F

TARGET_SR = 48000


def _clean_for_cer(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", s)).lower()


def char_error_rate(ref: str, hyp: str) -> float:
    r, h = _clean_for_cer(ref), _clean_for_cer(hyp)
    if not r:
        return 0.0
    m, n = len(r), len(h)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev, dp[j] = dp[j], cur
    return dp[n] / max(m, 1)


def trim_edge_silence(wav: np.ndarray, sr: int = TARGET_SR, pad_sec: float = 0.06, top_db: float = 36.0) -> np.ndarray:
    if len(wav) == 0:
        return wav
    hop = max(256, int(round(sr / 93.75)))
    frame_len = hop * 4
    _, idx = librosa.effects.trim(wav, top_db=top_db, frame_length=frame_len, hop_length=hop)
    s = max(0, idx[0] - int(pad_sec * sr))
    e = min(len(wav), idx[1] + int(pad_sec * sr))
    return wav[s:e]


def measure_wav_acoustics(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    eps = 1e-9
    dur = len(y) / sr
    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y.astype(np.float32)

    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0]
    rms_db = 20.0 * np.log10(rms + eps)
    p85 = float(np.percentile(rms_db, 85)) if len(rms_db) else -60.0
    thresh = p85 - 22.0
    voiced = rms_db > thresh
    active_rms = float(np.sqrt(np.mean(y.astype(np.float32) ** 2))) + eps
    active_rms_db = float(20.0 * np.log10(active_rms))

    f0 = librosa.yin(y16, fmin=65, fmax=420, sr=16000, frame_length=2048, hop_length=256)
    n = min(len(f0), len(voiced))
    f0_v = f0[:n][voiced[:n]]
    f0_v = f0_v[(f0_v > 70) & (f0_v < 400)]
    if len(f0_v) > 8:
        f0_med = float(np.median(f0_v))
        st = 12.0 * np.log2(f0_v / f0_med)
        f0_iqr = float(np.percentile(st, 75) - np.percentile(st, 25))
        brk = float(np.mean(np.abs(np.diff(st)) > 3.0))
    else:
        f0_med, f0_iqr, brk = 0.0, 0.0, 0.0

    return {
        "duration_sec": round(dur, 2),
        "rms_db": round(active_rms_db, 2),
        "f0_median_hz": round(f0_med, 1),
        "f0_iqr_st": round(f0_iqr, 2),
        "pitch_break_pct": round(brk * 100, 2),
    }


class SpeakerVerifier:
    """使用 Seed-TTS-eval 同源架构 WavLM-base-plus-sv 提取 L2 归一化说话人嵌入。"""

    def __init__(self, model_id: str = "microsoft/wavlm-base-plus-sv", device: str = "cuda:0"):
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

        self.device = device
        self.model_id = model_id
        print(f"[Eval SV] Loading {model_id}...", flush=True)
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioXVector.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def embed(self, y: np.ndarray, sr: int) -> torch.Tensor:
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y.astype(np.float32)
        inputs = self.fe(y16, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model(**inputs).embeddings.float()
        return F.normalize(emb, dim=-1)

    def build_gt_centroid(self, train_jsonl: Path, max_clips: int = 16) -> torch.Tensor:
        rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        step = max(1, len(rows) // max_clips)
        embs = []
        for r in rows[::step][:max_clips]:
            y16, _ = librosa.load(r["audio"], sr=16000, mono=True)
            embs.append(self.embed(y16, 16000))
        return F.normalize(torch.cat(embs, dim=0).mean(dim=0, keepdim=True), dim=-1)

    def cosine(self, y: np.ndarray, sr: int, centroid: torch.Tensor) -> float:
        emb = self.embed(y, sr)
        return float(F.cosine_similarity(emb, centroid).item())


class BackAsrVerifier:
    """使用 openai/whisper-large-v3-turbo (bf16) 执行反向转写与 CER 校对（直连 generate，兼容 transformers 4.x/5.x）。"""

    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo", device: str = "cuda:0"):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = device
        print(f"[Eval ASR] Loading {model_id}...", flush=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)

    @torch.inference_mode()
    def transcribe_and_cer(self, y: np.ndarray, sr: int, ref_text: str) -> Tuple[str, float]:
        y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y.astype(np.float32)
        chunk_samples = 28 * 16000
        parts = []
        for s in range(0, max(1, len(y16)), chunk_samples):
            seg = y16[s: s + chunk_samples]
            if len(seg) < 1600 and parts:
                break
            inp = self.processor(seg, sampling_rate=16000, return_tensors="pt").input_features.to(
                self.device, dtype=torch.bfloat16
            )
            pred_ids = self.model.generate(
                inp,
                language="zh",
                task="transcribe",
                temperature=0.0,
                num_beams=1,
            )
            txt = self.processor.decode(pred_ids[0], skip_special_tokens=True)
            if isinstance(txt, dict):
                txt = txt.get("text", "")
            parts.append(str(txt).strip())
        hyp = "".join(parts).strip()
        return hyp, char_error_rate(ref_text, hyp)


def make_room_tone_segment(room_bed: np.ndarray, n_samples: int, rng: random.Random) -> np.ndarray:
    if len(room_bed) == 0 or n_samples <= 0:
        return np.zeros(max(0, n_samples), dtype=np.float32)
    if len(room_bed) >= n_samples:
        start = rng.randint(0, len(room_bed) - n_samples)
        return room_bed[start: start + n_samples].copy()
    reps = int(math.ceil(n_samples / len(room_bed)))
    return np.tile(room_bed, reps)[:n_samples].copy()


def format_srt_ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, mmm = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"


def stitch_longform_48k(
    para_wavs: List[np.ndarray],
    plan: List[dict],
    room_bed: np.ndarray,
    sr: int = TARGET_SR,
    target_rms_db: float = -19.0,
    seed: int = 42,
) -> Tuple[np.ndarray, List[dict]]:
    """
    48kHz 广播级无缝母带拼接：
      - 温和线性段间响度对齐（限制 ±4 dB，不压缩动态）
      - 15ms 升余弦淡入淡出
      - 原声 48kHz 房间底噪 (-58 dBFS) 自然呼吸停顿（同主题 0.38–0.58s / 转折 0.68–0.92s）
    """
    rng = random.Random(seed)
    fade_n = int(0.015 * sr)
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, math.pi, fade_n, dtype=np.float32)))
    fade_out = 1.0 - fade_in

    pieces: List[np.ndarray] = []
    timeline: List[dict] = []
    cur_sec = 0.0

    for i, (w_raw, item) in enumerate(zip(para_wavs, plan)):
        w = trim_edge_silence(w_raw.astype(np.float32), sr)
        cur_rms = float(np.sqrt(np.mean(w ** 2))) + 1e-9
        cur_db = 20.0 * math.log10(cur_rms)
        gain_db = max(-4.0, min(4.0, target_rms_db - cur_db))
        w = w * (10 ** (gain_db / 20.0))

        pk = float(np.max(np.abs(w))) if len(w) else 0.0
        lim = 10 ** (-1.2 / 20.0)
        if pk > lim:
            w = w * (lim / pk)

        if len(w) > 2 * fade_n:
            w = w.copy()
            w[:fade_n] *= fade_in
            w[-fade_n:] *= fade_out

        dur = len(w) / sr
        timeline.append(
            {
                "index": item["index"],
                "start_sec": round(cur_sec, 3),
                "end_sec": round(cur_sec + dur, 3),
                "raw_text": item["raw_text"],
                "tts_text": item["tts_text"],
            }
        )
        pieces.append(w)
        cur_sec += dur

        ptype = item.get("pause_after_type", "end")
        if i < len(para_wavs) - 1 and ptype != "end":
            p_sec = rng.uniform(0.68, 0.92) if ptype == "turn" else rng.uniform(0.38, 0.58)
            p_samples = int(p_sec * sr)
            bed_seg = make_room_tone_segment(room_bed, p_samples, rng)
            pieces.append(bed_seg)
            cur_sec += p_samples / sr

    full = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    pk = float(np.max(np.abs(full))) if len(full) else 0.0
    lim = 10 ** (-1.0 / 20.0)
    if pk > lim:
        full = full * (lim / pk)
    return full, timeline
