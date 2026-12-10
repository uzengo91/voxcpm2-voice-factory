#!/usr/bin/env python3
"""
VoxCPM2 口播文本规范化与自然段落规划器 (oral_text_normalizer.py)

提供统一标准的中文全角标点规范化、数字/符号口语化、自定义读音词典纠正与 50–105 字自然段落切分，
确保短篇评测与 48kHz 长篇口播在统一口径下稳定输出。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

DEFAULT_PRONUNCIATION_LEXICON: Dict[str, str] = {
    "UP主": "阿婆主",
    "up主": "阿婆主",
    "Up主": "阿婆主",
    "TVC": "T V C",
    "Q&A": "Q and A",
    "Hz": "赫兹",
    "kHz": "千赫兹",
    "dB": "分贝",
    "HDR": "H D R",
    "RAW": "RAW",
    "LUT": "拉特",
    "ISO": "I S O",
    "GDP": "G D P",
    "CPI": "C P I",
    "Fed": "美联储",
}

DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")


def _int_to_cn(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_cn(-n)
    digits = "零一二三四五六七八九"
    units = ["", "十", "百", "千"]

    def under_10000(num: int) -> str:
        s = ""
        zero_flag = False
        for idx, ch in enumerate(str(num)[::-1]):
            d = int(ch)
            if d == 0:
                if s and not zero_flag:
                    zero_flag = True
            else:
                if zero_flag:
                    s = "零" + s
                    zero_flag = False
                s = digits[d] + units[idx] + s
        if s.startswith("一十"):
            s = s[1:]
        return s

    if n < 10000:
        return under_10000(n)
    if n < 100000000:
        hi, lo = divmod(n, 10000)
        hi_s = under_10000(hi) + "万"
        if lo == 0:
            return hi_s
        lo_s = under_10000(lo)
        if lo < 1000:
            return hi_s + "零" + lo_s
        return hi_s + lo_s
    return str(n).translate(DIGIT_MAP)


def normalize_chinese_punctuation(text: str) -> str:
    """统一中英文标点为标准全角中文标点，消除停顿信号分裂。"""
    s = text.strip()
    s = s.replace("﹐", "，").replace("､", "、").replace("﹔", "；").replace("﹕", "：")
    s = re.sub(r"(?<=[\u4e00-\u9fffA-Za-z0-9])\s*,\s*", "，", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*\?\s*", "？", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*!\s*", "！", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*:\s*", "：", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*;\s*", "；", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*\.\s*(?=$|[\u4e00-\u9fff\s])", "。", s)
    s = s.replace("——", "，").replace("--", "，").replace("……", "，").replace("...", "，")
    s = re.sub(r"[，,]{2,}", "，", s)
    s = re.sub(r"[。\.]{2,}", "。", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def oralize_for_tts(text: str, extra_lexicon: Optional[Dict[str, str]] = None) -> str:
    """将书面口播稿转为高自然度、零歧义的 TTS 输入文本。"""
    s = normalize_chinese_punctuation(text)
    lex = dict(DEFAULT_PRONUNCIATION_LEXICON)
    if extra_lexicon:
        lex.update(extra_lexicon)

    for k in sorted(lex.keys(), key=len, reverse=True):
        s = s.replace(k, lex[k])

    s = re.sub(r"(19\d{2}|20\d{2})年", lambda m: m.group(1).translate(DIGIT_MAP) + "年", s)

    def _pct(m):
        num = m.group(1)
        if "." in num:
            a, b = num.split(".", 1)
            return f"百分之{_int_to_cn(int(a))}点{b.translate(DIGIT_MAP)}"
        return f"百分之{_int_to_cn(int(num))}"

    s = re.sub(r"(\d+(?:\.\d+)?)%", _pct, s)
    s = re.sub(
        r"(\d+)\s*[-~～到至]\s*(\d+)",
        lambda m: f"{_int_to_cn(int(m.group(1)))}到{_int_to_cn(int(m.group(2)))}",
        s,
    )
    s = re.sub(
        r"(?<![A-Za-z0-9\.])(\d+)\.(\d+)(?![A-Za-z0-9\.])",
        lambda m: f"{_int_to_cn(int(m.group(1)))}点{m.group(2).translate(DIGIT_MAP)}",
        s,
    )

    def _num(m):
        val = int(m.group(0))
        if val <= 99999:
            return _int_to_cn(val)
        return m.group(0).translate(DIGIT_MAP)

    s = re.sub(r"(?<![A-Za-z0-9])\d{1,5}(?![A-Za-z0-9])", _num, s)
    return normalize_chinese_punctuation(s)


def count_spoken_units(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) + len(re.findall(r"[A-Za-z0-9]+", text))


def plan_longform_paragraphs(
    raw_script: str,
    min_units: int = 50,
    max_units: int = 105,
    extra_lexicon: Optional[Dict[str, str]] = None,
) -> List[dict]:
    """将长篇口播稿规划为自然段落列表（含原始字幕文案、规范化 TTS 文案与段间停顿类型）。"""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_script.strip()) if p.strip()]
    plan: List[dict] = []

    for p_idx, para in enumerate(raw_paras):
        para_clean = re.sub(r"\s+", " ", para).strip()
        if count_spoken_units(para_clean) <= max_units:
            plan.append(
                {
                    "index": len(plan) + 1,
                    "raw_text": para_clean,
                    "tts_text": oralize_for_tts(para_clean, extra_lexicon),
                    "units": count_spoken_units(para_clean),
                    "pause_after_type": "turn" if p_idx < len(raw_paras) - 1 else "end",
                }
            )
            continue

        sents = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", para_clean) if s.strip()]
        sub_chunks: List[str] = []
        buf = ""
        for sent in sents:
            cand = (buf + sent) if buf else sent
            if buf and count_spoken_units(cand) > max_units and count_spoken_units(buf) >= min_units:
                sub_chunks.append(buf)
                buf = sent
            else:
                buf = cand
        if buf:
            if sub_chunks and count_spoken_units(buf) < min_units // 2:
                sub_chunks[-1] = sub_chunks[-1] + buf
            else:
                sub_chunks.append(buf)

        for sc_idx, sc in enumerate(sub_chunks):
            is_last_sub = sc_idx == len(sub_chunks) - 1
            if is_last_sub and p_idx == len(raw_paras) - 1:
                ptype = "end"
            elif is_last_sub:
                ptype = "turn"
            else:
                ptype = "continue"
            plan.append(
                {
                    "index": len(plan) + 1,
                    "raw_text": sc,
                    "tts_text": oralize_for_tts(sc, extra_lexicon),
                    "units": count_spoken_units(sc),
                    "pause_after_type": ptype,
                }
            )

    return plan
