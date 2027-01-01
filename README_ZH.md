# AcadDetect-0.5B：可离线本地运行的中英双语学术 AI 文本检测器

[![DPL 1.2 license](https://img.shields.io/badge/license-DPL--1.2-d74727.svg)](LICENSE) [![发布清单](https://img.shields.io/badge/DPL-%E5%8F%91%E5%B8%83%E6%B8%85%E5%8D%95-555.svg)](RELEASE-SCHEDULE.md)

[English README](README.md)

**AcadDetect-0.5B** 是一款轻量级（FP16 仅占约 **1 GB 显存**、LoRA 权重约 **17.6 MB**）、可 **100% 离线本地运行**的中英双语学术论文 AI 检测器。基于 `Qwen/Qwen2.5-0.5B-Instruct`，采用 **Direct Binary-Logit-BCE** 损失函数，在严格整篇论文零泄露、长度对齐的中英 1:1 混合语料（覆盖**AI 独立生成**与**高隐蔽轻度润色**）上微调得到。

### 核心特点
- **隐私安全、完全离线**：支持 8 GB 消费级显卡或纯 CPU 本地运行，未发表论文与学位论文无需上传第三方商业平台。
- **中英学术双语联合建模**：1:1 混合英文 SCI 正文与中文理工科学术段落训练，跨语言共享 AI 写作指纹。
- **Direct Binary-Logit-BCE 训练配方**：直接对末尾位置的 `logit('1') - logit('0')` 计算二分类交叉熵，彻底避免高隐蔽润色样本上的全词表鞍点坍缩，直接输出校准后的 `P(AI)` 概率。

### 核心实测表现（严格整篇论文零泄露）

| 评测基准 | 零样本 (`Binoculars` 0.5B) | 冻结 0.5B + Joint Linear SVM | **AcadDetect-0.5B LoRA（本仓库）** |
|---|---:|---:|---:|
| **英文盲测总体（8 篇未见论文）** | — | 0.7452 | **0.8533** |
| ↳ 英文 AI 独立生成（含高隐蔽改写） | — | 0.9082 | **0.9893** (TPR 100.0%) |
| ↳ 英文极隐蔽轻度润色 | — | 0.5821 | **0.7172** |
| **英文跨模型盲测（未见生成器）** | — | 0.7156 | **0.7978** (生成 **0.9689** / 润色 0.6267) |
| **中文 2023 年前纯人类学术正文 vs AI** | 0.7132 | 0.9834 (FPR 6.1%) | **0.9993** (**0.0% 误杀**, 0/114) |
| **开放获取物理期刊历时队列（30 篇，2020–2026，零目标训练）** | 文章 AUROC 0.34 | 文章 AUROC 0.70 | **文章 AUROC 0.93** ($p = 0.0013$)<br>段落显著偏移 $p = 6.52 \times 10^{-13}$ |

### 快速开始

```bash
pip install -r requirements.txt

# 命令行离线检测单段文本
python detect.py --adapter openscikit/acad-detect-0.5b-bilingual --text "在此粘贴英文或中文学术段落"

# 启动本地离线网页界面（Gradio）
ADAPTER_ID=openscikit/acad-detect-0.5b-bilingual python app.py
```

### 局限性与负责任使用声明
- 本模型仅适用于**作者投稿前本地自查**与**宏观期刊群体趋势统计研究**，**严禁将单段概率得分作为学术不端的定罪依据**。
- 在英文极隐蔽轻度润色场景下，单段 AUROC 约 `0.7172` 且在未见英文纯人类段落上存在一定误报（`P >= 0.5` 时约 `19%`），跨学科/跨期刊使用时建议结合本领域 2022 年前纯人类基线校准阈值。

### 许可证
本项目代码与 LoRA 权重采用源码可见协议 **[Declaude Project License 1.2 (DPL 1.2)](LICENSE)**（`LicenseRef-Declaude-1.2`）发布，具体适用范围与声明见 **[发布清单 (RELEASE-SCHEDULE.md)](RELEASE-SCHEDULE.md)**。符合条件的接受者在接受条款后可自由使用、修改与商用，但排除 Anthropic 及其关联/持股方，且项目全流程禁止使用 Claude、Claude Code 等受限工具。

上游底座模型 `Qwen/Qwen2.5-0.5B-Instruct` 未包含在本仓库中，继续遵循其原 **Apache 2.0** 协议。
