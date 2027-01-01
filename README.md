# AcadDetect-0.5B: Offline Bilingual (EN/ZH) Academic AI-Text Detector

[![DPL 1.2 license](https://img.shields.io/badge/license-DPL--1.2-d74727.svg)](LICENSE) [![Release Schedule](https://img.shields.io/badge/DPL-Release%20Schedule-555.svg)](RELEASE-SCHEDULE.md)
[![Base Model](https://img.shields.io/badge/Base-Qwen2.5--0.5B--Instruct-purple.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

[中文文档 (README_ZH.md)](README_ZH.md)

**AcadDetect-0.5B** is a lightweight (~1 GB VRAM, ~17.6 MB LoRA adapter), 100% offline **English & Chinese academic AI-text detector** fine-tuned from `Qwen/Qwen2.5-0.5B-Instruct` using **Direct Binary-Logit-BCE** on strictly document-disjoint, length-aligned academic corpora covering both **independent AI generation** and **subtle surgical AI copy-editing/polishing**.

### Why AcadDetect-0.5B?
- **Privacy-First & Offline**: Runs locally on consumer laptops or 8 GB GPUs (`~1 GB` VRAM in FP16) so unpublished manuscripts and dissertations never leave your machine.
- **Built for Modern Academic Prose (EN + ZH)**: Trained on 1:1 balanced English SCI + Chinese doctoral dissertation pairs (strictly document-disjoint) including high-stealth AI copy-editing rather than 2023 abstract-only datasets.
- **Direct Binary-Logit-BCE Recipe**: Replaces full-vocabulary cross-entropy with `BCEWithLogitsLoss(logit('1') - logit('0'))` at the final prompt token, preventing saddle-point collapse on subtle AI-polished text and directly producing calibrated `P(AI)` probabilities.

---

### Benchmark Results (Document-Disjoint Evaluation)

All supervised models below were trained on the exact same 1,168 bilingual (584 EN + 584 ZH) length-aligned training split with zero document overlap across splits.

| Evaluation Benchmark | Zero-Shot (`Binoculars` 0.5B) | Frozen 0.5B + Joint Linear SVM | **AcadDetect-0.5B LoRA (This Repo)** |
|---|---:|---:|---:|
| **EN Blind Test — Overall (8 unseen papers)** | — | 0.7452 | **0.8533** |
| ↳ EN Independent AI Generation (incl. high-stealth) | — | 0.9082 | **0.9893** (TPR 100.0% @ 0.5) |
| ↳ EN Subtle Surgical AI Copy-Editing | — | 0.5821 | **0.7172** |
| **EN Cross-Generator Blind Test (Unseen LLM)** | — | 0.7156 | **0.7978** (Gen **0.9689** / Polish 0.6267) |
| **ZH Pre-2023 Dissertations vs AI (Zero-Leak)** | 0.7132 | 0.9834 (FPR 6.1%) | **0.9993** (**0.0% FPR**, 0/114) |
| **Open-Access Physics Cohort Audit (30 articles, 2020–2026, Zero Target Training)** | Article AUROC 0.34 | Article AUROC 0.70 | **Article AUROC 0.93** ($p = 0.0013$)<br>Paragraph shift $p = 6.52 \times 10^{-13}$ |

> *Note on the Open-Access Physics Cohort Audit*: Evaluated strictly at the macro cohort level (10 pre-2022 vs 10 2022–2025 vs 10 2026 open-access articles) with zero training on target articles. Mean flagged paragraph rate rises from `21.7%` (pre-2022) and `18.8%` (2022–2025) to `41.8%` (2026). Excluding 3 single-paragraph 2026 items yields an article-level AUROC of `0.9000`.

---

### Quick Start

```bash
pip install -r requirements.txt
```

#### 1. CLI Inference (Offline)
```bash
python detect.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter openscikit/acad-detect-0.5b-bilingual \
  --text "Dynamic mode decomposition provides a practical numerical framework..."
```
Score a multi-paragraph `.txt` (blank-line separated) or `.jsonl` (`{"text": "..."}`) file:
```bash
python detect.py --adapter openscikit/acad-detect-0.5b-bilingual --file draft.txt
```

#### 2. Python API
```python
from detect import BilingualAcademicDetector

det = BilingualAcademicDetector(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path="openscikit/acad-detect-0.5b-bilingual",
)
print(det.predict(["Your English or Chinese academic paragraph here."]))
```

#### 3. Local Offline WebUI (Gradio)
```bash
ADAPTER_ID=openscikit/acad-detect-0.5b-bilingual python app.py
```

---

### Reproducing the Training Recipe (8 GB GPU)

```bash
python training/train_binary_logit_bce.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --train_jsonl path/to/train.jsonl \
  --val_jsonl path/to/val.jsonl \
  --output_dir ./outputs/my_lora_adapter \
  --epochs 4 --grad_accum 8 --lr 2e-4 --r 16 --alpha 32
```

Classical Pattern Recognition baselines (Fisher LDA, Linear/RBF SVM, Shallow MLP over 40-D stylometric + dual-LM features):
```bash
python training/classical_baselines.py --train_jsonl train.jsonl --test_jsonl test.jsonl
```

---

### Limitations & Responsible Use
- **Not a Misconduct Proof Tool**: AI-text detectors are probabilistic. On subtle human-drafted + AI-polished English paragraphs, single-paragraph AUROC is `0.7172` with non-zero false positives (`~19%` at `P >= 0.5` on unseen English human prose). Never use single-paragraph scores as standalone evidence of academic misconduct.
- **Intended Use**: Private pre-submission self-checks by authors and macro-level longitudinal cohort studies (where multi-paragraph aggregation substantially reduces variance).
- **Domain Shift**: Thresholds calibrated on one discipline or journal style may shift on other genres; calibrate on known pre-2022 human baselines when auditing a new venue.

### License
Code and LoRA adapter weights in this project are released as source-available software under the **[Declaude Project License 1.2 (DPL 1.2)](LICENSE)** (`LicenseRef-Declaude-1.2`), governed by the accompanying **[Release Schedule](RELEASE-SCHEDULE.md)**. Eligible recipients may use, modify, and commercially deploy the material after accepting the terms; Anthropic and its affiliated/excluded parties and tools (including Claude and Claude Code) are excluded across the project.

The upstream base model `Qwen/Qwen2.5-0.5B-Instruct` is not redistributed here and remains licensed under the **Apache 2.0 License**.
