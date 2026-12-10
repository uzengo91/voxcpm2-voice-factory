# VoxCPM2 Voice Factory (`voxcpm2-voice-factory`)

> **OpenBMB/VoxCPM2 (2.29B · 原生 48kHz AudioVAE V2) 双轨声音后训练（LoRA + Full SFT）与长篇口播生产 Agent Skill**  
> 实测基于 **Google AI Ultra 20x / Colab Pro+ 算力积分（CU）** 动态拉取 Colab **L4 (24GB)** / **A100 (40GB/80GB)** 跑通端到端数据精洗、微调、评测与 48kHz 母带合成。

---

## 核心特性

- **双轨算力选型（开箱即用）**：
  - **轨道 A · LoRA 轻量微调**：仅需 5–10 分钟干净人声 + **Colab L4 (24GB)**，**10–14 分钟**出模，单说话人适配器仅 `~150–250 MB`。
  - **轨道 B · Full SFT 全参微调**：30–60 分钟多集语料 + **Colab A100 80GB（约 12.7 分钟）** 或 **A100 40GB（`--use-8bit-adam`）**，显式导出纯净 **`4.62 GB` `bf16` 推理模型**（砍掉官方默认的 32GB FP32 + `optimizer.pth` 膨胀），推理速度 `RTF 1.14`（比 LoRA 快 24%）。
- **48kHz 棚录级无损精洗管线**：GPU `Demucs htdemucs_ft` 去 BGM（A100 约 `11.8×` 实时）→ 65Hz 高通 + 线性 `-18 LUFS` 对齐（保留 10–18kHz 空气感）→ `Whisper-large-v3` 标点整句切分 → `WavLM-SV` 跨集声纹提纯 + 自动音区聚类。
- **双闭环生产级长篇合成 (`scripts/infer_voxcpm2.py`)**：内置 `Whisper-large-v3-turbo` 反向 CER ≤ 6% 校验、`WavLM-SV` 声纹校验、Best-of-3 优选、`ultimate` 句首吞字自动回退 `ref` 模式、48kHz 原声底噪无缝拼接与精准 `.srt` 字幕导出。
- **内置 6 条 Colab CUDA 13 / `transformers 5.x` 实战避坑护栏**：绕过海外 ModelScope 限速、`faster-whisper`/`ctranslate2` CUDA 13 崩溃、`transformers 5.x` 空 offsets、>30s 吞 EOS 死循环与 `pure` 盲读基频漂移。

---

## 快速安装（Agent Skill）

兼容 **Claude Code / Antigravity / Codex / Cursor** 等主流 Agent Skill 规范：

```bash
# 方式 1：通过 skills CLI 一键安装
npx skills add uzengo91/voxcpm2-voice-factory

# 方式 2：手动克隆到本地 skills 目录
git clone https://github.com/uzengo91/voxcpm2-voice-factory.git ~/.agents/skills/voxcpm2-voice-factory
```

---

## 轨道对比一览

| 维度 | 轨道 A · LoRA（L4 24GB） | 轨道 B · Full SFT（A100 80GB / 40GB） |
| :--- | :--- | :--- |
| 干净人声需求 | 5–10 分钟 | 30–60 分钟（精洗后 30–38 分钟） |
| 推荐 Colab GPU | **L4 (24GB)**（~17–20 GB VRAM） | **A100 80GB**（~65.3 GB）或 **A100 40GB**（8bit Adam ~32 GB） |
| 训练耗时 | ~10–14 分钟（100 steps） | ~12.7 分钟（80G，350 steps）/ ~25–35 分钟（40G） |
| 产物大小 | `~150–250 MB` 适配器 | **`4.62 GB`** 独立纯净 `model_bf16/` |
| 推理速度（RTF） | `1.46–1.50` | **`1.14`**（快 24%） |
| 推荐推理模式 | `auto`（绑定 9–12s 参考音） | `auto`（绑定 9–12s 参考音，默认跳过 `pure`） |

---

## 目录结构

```text
voxcpm2-voice-factory/
├── SKILL.md                          # Agent Skill 主指令文件（遵循标准 Skill 规范）
├── README.md                         # 项目说明与快速上手
├── LICENSE                           # MIT License
└── scripts/
    ├── README.md                     # 完整 CLI 参数手册与避坑清单
    ├── curate_voxcpm2_dataset.py     # 轨道 A：48kHz 语料精洗与自动音区聚类
    ├── prepare_full_sft_corpus.py    # 轨道 B：多集 GPU Demucs + Whisper + WavLM-SV 提纯
    ├── train_voxcpm2_lora.py         # 轨道 A：L4 安全显存 LoRA 微调编排
    ├── train_voxcpm2_full_sft.py     # 轨道 B：A100 全参微调 + 纯净 4.62GB bf16 导出
    ├── eval_voxcpm2_lora.py          # 轨道 A：LoRA 多模式闭环评测
    ├── eval_and_longform_full_sft.py # 轨道 B：Full SFT 短篇优选 + 48kHz 长篇评测
    ├── infer_voxcpm2.py              # 双轨统一生产推理入口（WAV + SRT + QA JSON）
    ├── longform_voxcpm2_tts.py       # 轨道 A 批量长篇口播合成
    ├── run_voxcpm2_zero_shot.py      # 零样本基线对比脚本
    ├── oral_text_normalizer.py       # 口播文本规范化、读音词典与自然分段
    └── voxcpm2_eval_utils.py         # WavLM-SV / Whisper CER / F0 评测与 48kHz 母带拼接
```

详细命令行用法请参阅 [`SKILL.md`](./SKILL.md) 与 [`scripts/README.md`](./scripts/README.md)。

---

## 合规与伦理声明

本工具与 Skill 仅用于**本人声音**或**已获得说话人明确书面授权**的音频研究与内容制作，严禁用于任何未经授权的声音仿冒、欺诈或侵权用途。

## License

MIT License. Based on [OpenBMB/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2).
