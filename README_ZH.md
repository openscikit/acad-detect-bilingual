# AcadDetect-0.5B：可离线本地运行的中英双语学术 AI 文本检测器

[![DPL 1.2 license](https://img.shields.io/badge/license-DPL--1.2-d74727.svg)](LICENSE) [![发布清单](https://img.shields.io/badge/DPL-%E5%8F%91%E5%B8%83%E6%B8%85%E5%8D%95-555.svg)](RELEASE-SCHEDULE.md) [![模型权重](https://img.shields.io/badge/HuggingFace-v1.1%20%E6%9D%83%E9%87%8D-yellow.svg)](https://huggingface.co/OpenSciKit/acad-detect-0.5b-bilingual) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openscikit/acad-detect-bilingual/blob/main/demo.ipynb)

[English README](README.md)

**AcadDetect-0.5B (`v1.1`)** 是一款轻量级（FP16 仅占约 **1 GB 显存**、LoRA 权重约 **17.6 MB**）、可 **100% 离线本地运行**的中英双语学术论文 AI 检测器。基于 `Qwen/Qwen2.5-0.5B-Instruct`，采用 **Direct Binary-Logit-BCE** 损失函数微调得到。

### 核心特点
- **隐私安全、完全离线**：支持 8 GB 消费级显卡或纯 CPU 本地运行，未发表论文与学位论文无需上传第三方商业平台。
- **双语全能覆盖**：基于严格零泄露的 **2,568 条多时代混合训练集**（`1,168` 条现代中英高隐蔽学术样本 + `700` 条 `M4-EN ArXiv` 训练集 + `700` 条 `HC3-ZH` 训练集），单份 17.6 MB 权重同时覆盖中英文现代高隐蔽学术生成、极轻度外科润色以及经典公开 AI 检测基准。
- **Direct Binary-Logit-BCE 训练配方**：直接对末尾位置的 `logit('1') - logit('0')` 计算二分类交叉熵，彻底避免高隐蔽润色样本上的全词表鞍点坍缩，直接输出校准后的 `P(AI)` 概率。

### 7 套双向正面对决成绩（对比 3 个主流开源检测器）

下表在同一套严格防泄露测试集上对比 **AcadDetect-0.5B (`v1.1`)** 与 3 个主流开源检测器（`fakespot-ai/roberta-base-ai-text-detection-v1` 125M、`SuperAnnotate/ai-detector` 355M、`desklib/ai-text-detector-v1.01` 435M），指标为 AUROC（括号内为默认阈值 `P >= 0.5` 下的误报率 FPR / 召回率 TPR）。

#### 一、现代高隐蔽中英学术基准（严格整篇论文零泄露）

| 评测基准 | `fakespot` (125M) | `SuperAnnotate` (355M) | `Desklib` (435M) | **AcadDetect-0.5B (`v1.1`)** |
|---|---:|---:|---:|---:|
| **英文盲测总体（8 篇未见论文）** | 0.4222 (FPR 23.3%) | 0.4379 (FPR 49.3%) | 0.5104 (FPR 12.3%) | **0.8468** (FPR **15.1%**) |
| ↳ 英文 AI 独立生成（含高隐蔽改写） | 0.3303 | 0.3692 | 0.4928 | **0.9728** (TPR **100.0%**) |
| ↳ 英文极隐蔽轻度润色 | 0.5142 | 0.5066 | 0.5281 | **0.7209** |
| **英文跨模型盲测（未见生成器，OOD）** | 0.4922 | 0.6133 | 0.5011 | **0.8083** (生成 0.9422 / 润色 **0.6744**) |
| **中文 2023 年前纯人类学术正文 vs AI** | 0.5050 (FPR 99.1%) | 0.3245 (FPR 100%) | 0.4290 (TPR 5.2%) | **0.9999** (**0.0% 误杀**, TPR 98.4%) |
| **开放获取物理期刊历时队列（30 篇，OOD）** | 段落 0.6404 / 整篇 0.62 | 段落 0.6757 / 整篇 0.80 | 段落 0.6461 / 整篇 0.60 | **段落 0.7523** ($p=6.9\times 10^{-29}$) / **整篇 0.87** |

#### 二、经典 2023 公开基准（同源防泄露测试集 & 100% 未见 OOD）

| 公开基准 | `fakespot` (125M) | `SuperAnnotate` (355M) | `Desklib` (435M) | **AcadDetect-0.5B (`v1.1`)** |
|---|---:|---:|---:|---:|
| **`M4-EN ArXiv`**（400 对独立测试集） | 0.9505 (FPR 4.8%) | 0.8878 (FPR 19.2%) | 0.9230 (FPR 9.0%) | **0.9878** (**FPR 4.0%** / TPR **93.8%**) |
| **`HC3-ZH`**（400 对独立测试集） | 0.5180 (FPR 94.2%) | 0.7206 (FPR 97.8%) | 0.7271 (FPR 25.5%) | **0.9981** (**FPR 2.25%** / TPR **98.0%**) |
| **`M4-ZH`（100% 未见 OOD，500 对）** | 0.5169 (FPR 80.4%) | 0.8006 (FPR 97.6%) | 0.7291 (FPR 26.2%) | **0.9929** (**FPR 0.0%** / TPR **84.4%**) |

> *评测口径说明*：3 个公开开源检测器均为直接开箱评测；`AcadDetect-0.5B v1.1` 纳入了 `M4-EN ArXiv` 与 `HC3-ZH` 官方训练集各 350 对（与测试集严格零重叠），而 **`M4-ZH`（500 对）、`test_minimax_en` 与 30 篇开放物理期刊全程 0 条入训/入验，属于 100% 纯未见 OOD 盲测**。

### 快速开始

```bash
pip install -r requirements.txt

# 命令行离线检测单段文本
python detect.py --adapter OpenSciKit/acad-detect-0.5b-bilingual --text "在此粘贴英文或中文学术段落"

# 启动本地离线网页界面（Gradio）
ADAPTER_ID=OpenSciKit/acad-detect-0.5b-bilingual python app.py
```

### 局限性与负责任使用声明
- 本模型仅适用于**作者投稿前本地自查**与**宏观期刊群体趋势统计研究**，**严禁将单段概率得分作为学术不端的定罪依据**。
- 在英文极隐蔽轻度润色场景下，单段 AUROC 约 `0.7209` 且在未见英文纯人类段落上存在一定误报（`P >= 0.5` 时约 `15.1%`），跨学科/跨期刊使用时建议结合本领域 2022 年前纯人类基线校准阈值。

### 许可证
本项目代码与 LoRA 权重采用源码可见协议 **[Declaude Project License 1.2 (DPL 1.2)](LICENSE)**（`LicenseRef-Declaude-1.2`）发布，具体适用范围与声明见 **[发布清单 (RELEASE-SCHEDULE.md)](RELEASE-SCHEDULE.md)**。符合条件的接受者在接受条款后可自由使用、修改与商用，但排除 Anthropic 及其关联/持股方，且项目全流程禁止使用 Claude、Claude Code 等受限工具。

上游底座模型 `Qwen/Qwen2.5-0.5B-Instruct` 未包含在本仓库中，继续遵循其原 **Apache 2.0** 协议。
