# AcadDetect-0.5B: Offline Bilingual (EN/ZH) Academic AI-Text Detector

[![DPL 1.2 license](https://img.shields.io/badge/license-DPL--1.2-d74727.svg)](LICENSE) [![Release Schedule](https://img.shields.io/badge/DPL-Release%20Schedule-555.svg)](RELEASE-SCHEDULE.md)
[![Base Model](https://img.shields.io/badge/Base-Qwen2.5--0.5B--Instruct-purple.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Weights](https://img.shields.io/badge/HuggingFace-v1.1%20Weights-yellow.svg)](https://huggingface.co/OpenSciKit/acad-detect-0.5b-bilingual)

[中文文档 (README_ZH.md)](README_ZH.md)

**AcadDetect-0.5B** is a lightweight (~1 GB VRAM in FP16, ~17.6 MB PEFT LoRA adapter), 100% offline **English & Chinese academic AI-text detector** fine-tuned from `Qwen/Qwen2.5-0.5B-Instruct` using **Direct Binary-Logit-BCE**.

**What's New in `v1.1` (All-Round Bilingual Upgrade)**:
- Trained from the base model on a strictly leak-free **2,568-row multi-regime mix** (`1,168` modern EN/ZH academic pairs + `700` `M4-EN ArXiv` train rows + `700` `HC3-ZH` train rows), while keeping **`M4-ZH` (500 pairs), unseen-LLM English (`test_minimax_en`), and 30 open-access physics articles (2020–2026) 100% unseen OOD**.
- Resolves the cross-era domain gap: retains strong detection on modern high-stealth academic generation & subtle copy-editing (while reducing unseen English human FPR from `19.2%` to `15.1%` and boosting physics cohort paragraph AUROC from `0.6626` to `0.7523`), and achieves **`0.9878`–`0.9981`** AUROC across classic 2023 public benchmarks—including **`0.9929` AUROC (`0.0%` FPR)** zero-shot on unseen **`M4-ZH`**.
- **Drop-in Compatible**: Same PEFT LoRA architecture (`r=16`, `alpha=32`, 8.80M trainable parameters); no inference code changes required.

### Why AcadDetect-0.5B?
- **Privacy-First & Offline**: Runs locally on consumer laptops or 8 GB GPUs (`~1 GB` VRAM in FP16) so unpublished manuscripts and dissertations never leave your machine.
- **Covers Both Modern Academic Prose & Classic Benchmarks (EN + ZH)**: Handles independent AI generation, subtle surgical AI copy-editing, and classic 2023–2026 bilingual benchmarks in a single 17.6 MB adapter.
- **Direct Binary-Logit-BCE Recipe**: Replaces full-vocabulary cross-entropy with `BCEWithLogitsLoss(logit('1') - logit('0'))` at the final prompt token, preventing saddle-point collapse on subtle AI-polished text and directly producing calibrated `P(AI)` probabilities.

### Head-to-Head Benchmark Results (7-Suite Bidirectional Evaluation)

We evaluate **AcadDetect-0.5B `v1.1`** against **`v1.0`** and three widely used open-source detectors (`fakespot-ai/roberta-base-ai-text-detection-v1` 125M, `SuperAnnotate/ai-detector` 355M, and `desklib/ai-text-detector-v1.01` 435M) on the exact same held-out splits (AUROC; FPR/TPR reported at default threshold `P >= 0.5`).

#### 1. Modern High-Stealth Bilingual Academic Suites (Document-Disjoint)

| Evaluation Benchmark | `fakespot` (125M) | `SuperAnnotate` (355M) | `Desklib` (435M) | AcadDetect `v1.0` | **AcadDetect `v1.1` (Current)** |
|---|---:|---:|---:|---:|---:|
| **EN Blind Test — Overall (8 unseen papers)** | 0.4222 (FPR 23.3%) | 0.4379 (FPR 49.3%) | 0.5104 (FPR 12.3%) | **0.8533** (FPR 19.2%) | **0.8468** (FPR **15.1%**) |
| ↳ EN Independent AI Generation (high-stealth) | 0.3303 | 0.3692 | 0.4928 | **0.9893** (TPR 100%) | **0.9728** (TPR **100.0%**) |
| ↳ EN Subtle Surgical AI Copy-Editing | 0.5142 | 0.5066 | 0.5281 | 0.7172 | **0.7209** |
| **EN Cross-Generator Blind Test (Unseen LLM, OOD)** | 0.4922 | 0.6133 | 0.5011 | 0.7978 | **0.8083** (Gen 0.9422 / Pol **0.6744**) |
| **ZH Pre-2023 Dissertations vs AI (Zero-Leak)** | 0.5050 (FPR 99.1%) | 0.3245 (FPR 100%) | 0.4290 (TPR 5.2%) | 0.9993 (FPR 0.0%) | **0.9999** (**0.0% FPR**, TPR 98.4%) |
| **Open-Access Physics Cohort (30 articles, 2020–2026, OOD)** | Para 0.6404 / Art 0.62 | Para 0.6757 / Art 0.80 | Para 0.6461 / Art 0.60 | Para 0.6626 / **Art 0.93** | **Para 0.7523** ($p=6.9\times 10^{-29}$) / **Art 0.87** ($p=0.0058$) |

#### 2. Classic 2023 Public Benchmarks (Zero-Shot OOD & Disjoint Test Splits)

| Public Benchmark | `fakespot` (125M) | `SuperAnnotate` (355M) | `Desklib` (435M) | AcadDetect `v1.0` (Zero-Shot) | **AcadDetect `v1.1` (Current)** |
|---|---:|---:|---:|---:|---:|
| **`M4-EN ArXiv`** (400 disjoint test pairs) | 0.9505 (FPR 4.8%) | 0.8878 (FPR 19.2%) | 0.9230 (FPR 9.0%) | 0.2844 | **0.9878** (**FPR 4.0%** / TPR **93.8%**) |
| **`HC3-ZH`** (400 disjoint test pairs) | 0.5180 (FPR 94.2%) | 0.7206 (FPR 97.8%) | 0.7271 (FPR 25.5%) | 0.1953 | **0.9981** (**FPR 2.25%** / TPR **98.0%**) |
| **`M4-ZH` (100% Unseen Zero-Shot OOD, 500 pairs)** | 0.5169 (FPR 80.4%) | 0.8006 (FPR 97.6%) | 0.7291 (FPR 26.2%) | 0.1813 | **0.9929** (**FPR 0.0%** / TPR **84.4%**) |

> *Evaluation Protocol Notes*:
> 1. The three public open-source detectors are evaluated **off-the-shelf** (pretrained public weights) on all 7 suites; `AcadDetect v1.0` was trained only on modern bilingual academic data, whereas `v1.1` adds 350 disjoint training pairs each from `M4-EN ArXiv` and `HC3-ZH`. **`M4-ZH` (500 pairs), `test_minimax_en`, and the 30-article physics cohort are 100% unseen OOD** for `v1.1` (zero rows in train or validation).
> 2. On the 30-article open-access physics cohort (10 pre-2022 vs 10 2022–2025 vs 10 2026), `v1.1` flagged paragraph rate rises monotonically from `14.7%` (pre-2022, mean `0.1646`) and `20.6%` (2022–2025, mean `0.2178`) to `46.1%` (2026, mean `0.4620`, Mann–Whitney $p = 6.92 \times 10^{-29}$).

### Quick Start

```bash
pip install -r requirements.txt
```

#### 1. CLI Inference (Offline)
```bash
python detect.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter OpenSciKit/acad-detect-0.5b-bilingual \
  --text "Dynamic mode decomposition provides a practical numerical framework..."
```
Score a multi-paragraph `.txt` (blank-line separated) or `.jsonl` (`{"text": "..."}`) file:
```bash
python detect.py --adapter OpenSciKit/acad-detect-0.5b-bilingual --file draft.txt
```

#### 2. Python API
```python
from detect import BilingualAcademicDetector

det = BilingualAcademicDetector(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path="OpenSciKit/acad-detect-0.5b-bilingual",
)
print(det.predict(["Your English or Chinese academic paragraph here."]))
```

#### 3. Local Offline WebUI (Gradio)
```bash
ADAPTER_ID=OpenSciKit/acad-detect-0.5b-bilingual python app.py
```

### Reproducing the Training Recipe (8 GB GPU)

```bash
python training/train_binary_logit_bce.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --train_jsonl path/to/train.jsonl \
  --val_jsonl path/to/val.jsonl \
  --output_dir ./outputs/my_lora_adapter \
  --epochs 3 --grad_accum 8 --lr 2e-4 --r 16 --alpha 32
```

Classical Pattern Recognition baselines (Fisher LDA, Linear/RBF SVM, Shallow MLP over 40-D stylometric + dual-LM features):
```bash
python training/classical_baselines.py --train_jsonl train.jsonl --test_jsonl test.jsonl
```

### Limitations & Responsible Use
- **Not a Misconduct Proof Tool**: AI-text detectors are probabilistic. On subtle human-drafted + AI-polished English paragraphs, single-paragraph AUROC is `0.7209` with non-zero false positives (`~15.1%` at `P >= 0.5` on unseen English human prose). Never use single-paragraph scores as standalone evidence of academic misconduct.
- **Intended Use**: Private pre-submission self-checks by authors and macro-level longitudinal cohort studies (where multi-paragraph aggregation substantially reduces variance).
- **Domain Shift**: Thresholds calibrated on one discipline or journal style may shift on other genres; calibrate on known pre-2022 human baselines when auditing a new venue.

### License
Code and LoRA adapter weights in this project are released as source-available software under the **[Declaude Project License 1.2 (DPL 1.2)](LICENSE)** (`LicenseRef-Declaude-1.2`), governed by the accompanying **[Release Schedule](RELEASE-SCHEDULE.md)**. Eligible recipients may use, modify, and commercially deploy the material after accepting the terms; Anthropic and its affiliated/excluded parties and tools (including Claude and Claude Code) are excluded across the project.

The upstream base model `Qwen/Qwen2.5-0.5B-Instruct` is not redistributed here and remains licensed under the **Apache 2.0 License**.
