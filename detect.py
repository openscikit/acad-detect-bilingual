#!/usr/bin/env python3
"""
Offline Bilingual (EN/ZH) Academic AI-Text Detector (0.5B LoRA).
Loads standard Hugging Face PEFT LoRA weights (`adapter_model.safetensors`)
with automatic fallback when `peft` is not installed.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are an academic AI-text detection expert. Judge whether the given academic paragraph "
    "(English or Chinese) is purely human-written (output 0) or AI-generated/AI-polished (output 1). "
    "Output ONLY a single digit 0 or 1, with no other text."
)
USER_TEMPLATE = (
    "Judge whether the following academic paragraph is purely human-written (0) "
    "or AI-generated/AI-polished (1):\n\n{text}"
)


class _FallbackLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, lora_A: torch.Tensor, lora_B: torch.Tensor, scaling: float):
        super().__init__()
        self.base = base
        self.register_buffer("lora_A", lora_A.to(dtype=base.weight.dtype, device=base.weight.device))
        self.register_buffer("lora_B", lora_B.to(dtype=base.weight.dtype, device=base.weight.device))
        self.scaling = scaling

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + delta


def _load_adapter_fallback(model: nn.Module, adapter_path: Path):
    cfg = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    state = load_file(str(adapter_path / "adapter_model.safetensors"))

    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in state.items():
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model."):]
        if clean.endswith(".lora_A.weight"):
            prefix = clean[: -len(".lora_A.weight")]
            pairs.setdefault(prefix, {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            prefix = clean[: -len(".lora_B.weight")]
            pairs.setdefault(prefix, {})["B"] = v

    loaded = 0
    for prefix, ab in pairs.items():
        parts = prefix.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf_name = parts[-1]
        base_layer = getattr(parent, leaf_name)
        setattr(parent, leaf_name, _FallbackLoRALinear(base_layer, ab["A"], ab["B"], scaling))
        loaded += 1
    if loaded == 0:
        raise RuntimeError(f"No LoRA weights matched from {adapter_path}")
    return model


class BilingualAcademicDetector:
    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_path: str = "./hf_model_05b",
        device: Optional[str] = None,
        max_length: int = 640,
        local_files_only: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local_files_only)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=self.dtype,
            local_files_only=local_files_only,
        ).to(self.device)

        adapter_local = Path(adapter_path)
        use_peft = False
        try:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base, adapter_path)
            use_peft = True
        except ImportError:
            if not adapter_local.exists():
                raise ImportError(
                    "Install `peft` (`pip install peft`) to load remote Hugging Face adapters, "
                    "or pass a local directory containing adapter_model.safetensors."
                )
            self.model = _load_adapter_fallback(base, adapter_local)

        self.model.eval()
        self.backend = "peft" if use_peft else "native-safetensors"
        self.id_0 = self.tokenizer.encode("0", add_special_tokens=False)[-1]
        self.id_1 = self.tokenizer.encode("1", add_special_tokens=False)[-1]

    def _build_ids(self, text: str) -> List[int]:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(text=text.strip())},
        ]
        prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > self.max_length:
            ids = ids[: self.max_length - 48] + ids[-48:]
        return ids

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 4) -> List[Dict]:
        encoded = [(i, self._build_ids(t)) for i, t in enumerate(texts)]
        encoded.sort(key=lambda x: len(x[1]))
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        results = [None] * len(texts)

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_l = max(len(ids) for _, ids in chunk)
            input_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=self.device)
            attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.device)
            last_pos = []
            for bi, (_, ids) in enumerate(chunk):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn[bi, :L] = 1
                last_pos.append(L - 1)

            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self.model(input_ids=input_ids, attention_mask=attn).logits
            else:
                logits = self.model(input_ids=input_ids, attention_mask=attn).logits

            for bi, (orig_idx, _) in enumerate(chunk):
                lp = last_pos[bi]
                diff = (logits[bi, lp, self.id_1].float() - logits[bi, lp, self.id_0].float()).item()
                prob = 1.0 / (1.0 + math.exp(-max(min(diff, 30.0), -30.0)))
                label = "Likely AI-generated / AI-polished" if prob >= 0.5 else "Likely Human-written"
                results[orig_idx] = {
                    "prob_ai": round(prob, 4),
                    "logit_diff": round(diff, 4),
                    "prediction": int(prob >= 0.5),
                    "verdict": label,
                }
        return results


def main():
    parser = argparse.ArgumentParser(description="Offline Bilingual Academic AI-Text Detector (0.5B)")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", required=True, help="Local adapter directory or HF repo ID")
    parser.add_argument("--text", default=None, help="Single paragraph to score")
    parser.add_argument("--file", default=None, help="Path to .txt (blank-line separated) or .jsonl (field: text)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--local_only", action="store_true")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    texts = []
    if args.text:
        texts = [args.text]
    elif args.file:
        p = Path(args.file)
        if p.suffix.lower() == ".jsonl":
            texts = [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            texts = [seg.strip() for seg in p.read_text(encoding="utf-8").split("\n\n") if seg.strip()]
    else:
        parser.error("Provide --text or --file")

    det = BilingualAcademicDetector(
        base_model=args.base_model,
        adapter_path=args.adapter,
        local_files_only=args.local_only,
    )
    preds = det.predict(texts, batch_size=args.batch_size)
    if args.json:
        print(json.dumps(preds, ensure_ascii=False, indent=2))
    else:
        for i, (t, r) in enumerate(zip(texts, preds), 1):
            preview = t.replace("\n", " ")[:60]
            print(f"[{i}] P(AI)={r['prob_ai']*100:5.1f}% | {r['verdict']} | \"{preview}...\"")


if __name__ == "__main__":
    main()
