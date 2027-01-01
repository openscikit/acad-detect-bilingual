# Release Schedule — Declaude Project License 1.2

This Release Schedule designates the covered release for `acad-detect-bilingual` under the [Declaude Project License 1.2](LICENSE) (`LicenseRef-Declaude-1.2`).

| Field | Value |
| --- | --- |
| **Licensor and copyright notice** | Copyright (c) 2026–2027 openscikit |
| **Project and release** | `acad-detect-bilingual` — Release `v1.0.0` |
| **Covered revision** | Release tag `v1.0.0` on `https://github.com/openscikit/acad-detect-bilingual` and the matching LoRA adapter snapshot `openscikit/acad-detect-0.5b-bilingual` |
| **Effective date** | `2027-01-01T11:15:00Z` |
| **Included materials** | Repository source code, scripts, and documentation (`README.md`, `README_ZH.md`, `detect.py`, `app.py`, `requirements.txt`, `training/train_binary_logit_bce.py`, `training/classical_baselines.py`) and the fine-tuned LoRA adapter weights (`adapter_model.safetensors`, `adapter_config.json`, Model Card) |
| **Exclusions** | Upstream base model `Qwen/Qwen2.5-0.5B-Instruct` (licensed under the Apache License 2.0 by the Qwen Team) and third-party Python packages listed in `requirements.txt` (PyTorch, Transformers, Gradio, scikit-learn, safetensors, etc.), which remain governed by their respective upstream licenses |
| **Terms** | Declaude Project License 1.2 (`LicenseRef-Declaude-1.2`) — https://github.com/openscikit/acad-detect-bilingual/blob/main/LICENSE |
| **Schedule** | https://github.com/openscikit/acad-detect-bilingual/blob/main/RELEASE-SCHEDULE.md |
| **Acceptance process** | Before using, modifying, hosting, or redistributing the Material under DPL 1.2, eligible recipients must review both `LICENSE` and this `RELEASE-SCHEDULE.md` and record an explicit, dated acceptance confirming eligibility under §1 (including ownership exclusions) and compliance with §§2–7, retained for 24 months per §5 |
| **Private notices** | Private incident reports and compliance inquiries: `376282687+openscikit@users.noreply.github.com` (or private repository security advisory; omit secrets, raw prompts, and personal data) |

## Third-Party Notices

- **Qwen2.5-0.5B-Instruct** — Copyright (c) Alibaba Cloud / Qwen Team. Licensed under the Apache License 2.0. The base model is not redistributed in this repository and remains subject to its original Apache 2.0 license.
