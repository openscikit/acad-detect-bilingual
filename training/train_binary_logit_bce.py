#!/usr/bin/env python3
"""
Direct Binary-Logit-BCE LoRA Training Script for Bilingual Academic AI-Text Detection.
Computes BCEWithLogitsLoss directly on `logit('1') - logit('0')` at the final prompt position,
avoiding full-vocabulary cross-entropy saddle-point collapse on subtle AI-polished academic text.
Runs on a single 8 GB consumer GPU (FP16 + gradient checkpointing + LoRA r=16).
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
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


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features), dtype=torch.float32, device=base_layer.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r), dtype=torch.float32, device=base_layer.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x).float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"), r=16, alpha=32, dropout=0.05):
    for p in model.parameters():
        p.requires_grad = False
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))


def export_peft_safetensors(model, out_dir: Path, base_model_id: str, r: int, alpha: int, dropout: float, targets):
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_state = {}
    for k, v in model.state_dict().items():
        if k.endswith(".lora_A") or k.endswith(".lora_B"):
            peft_key = f"base_model.model.{k}.weight"
            peft_state[peft_key] = v.detach().to(torch.float16).cpu().contiguous()
    save_file(peft_state, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "fan_in_fan_out": False,
        "bias": "none",
        "target_modules": list(targets),
        "modules_to_save": None,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_ids(tok, text, max_len=640):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(text=text)},
    ]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return ids[: max_len - 48] + ids[-48:] if len(ids) > max_len else ids


@torch.no_grad()
def eval_probs(model, tok, rows, id_0, id_1, max_len=640, batch_size=4):
    model.eval()
    probs = np.zeros(len(rows), dtype=np.float32)
    encoded = [(i, build_ids(tok, r["text"], max_len)) for i, r in enumerate(rows)]
    encoded.sort(key=lambda x: len(x[1]))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for s in range(0, len(encoded), batch_size):
        ch = encoded[s : s + batch_size]
        ml = max(len(ids) for _, ids in ch)
        inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device="cuda")
        att = torch.zeros((len(ch), ml), dtype=torch.long, device="cuda")
        lpos = []
        for bi, (_, ids) in enumerate(ch):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
            att[bi, :L] = 1
            lpos.append(L - 1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=inp, attention_mask=att).logits
        for bi, (oi, _) in enumerate(ch):
            diff = (logits[bi, lpos[bi], id_1].float() - logits[bi, lpos[bi], id_0].float()).item()
            probs[oi] = 1.0 / (1.0 + math.exp(-max(min(diff, 30.0), -30.0)))
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train_jsonl", required=True, help="JSONL with fields: text, label (0/1)")
    ap.add_argument("--val_jsonl", required=True, help="JSONL with fields: text, label (0/1)")
    ap.add_argument("--output_dir", default="./outputs/acad_detect_05b_lora")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.float16).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    inject_lora(model, targets=targets, r=args.r, alpha=args.alpha, dropout=0.05)

    id_0 = tok.encode("0", add_special_tokens=False)[-1]
    id_1 = tok.encode("1", add_special_tokens=False)[-1]
    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)
    y_val = np.array([r["label"] for r in val_rows])
    tr_data = [(build_ids(tok, r["text"], args.max_len), float(r["label"])) for r in train_rows]

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    total_steps = (len(tr_data) * args.epochs) // args.grad_accum
    warmup = max(1, int(0.06 * total_steps))
    best_auc, step = -1.0, 0

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(tr_data)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        for i, si in enumerate(order):
            ids, lbl = tr_data[si]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            yt = torch.tensor([lbl], dtype=torch.float32, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=inp).logits
                diff = (logits[0, -1, id_1].float() - logits[0, -1, id_0].float()).unsqueeze(0)
                loss = F.binary_cross_entropy_with_logits(diff, yt) / args.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(order):
                step += 1
                lr = args.lr * (step / warmup) if step <= warmup else args.lr * 0.5 * (1.0 + math.cos(math.pi * min((step - warmup) / max(1, total_steps - warmup), 1.0)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if (i + 1) == len(order) // 2 or (i + 1) == len(order):
                vp = eval_probs(model, tok, val_rows, id_0, id_1, args.max_len)
                auc = float(roc_auc_score(y_val, vp))
                print(f"[ep={ep} step={step}] val_auroc={auc:.4f}", flush=True)
                if auc > best_auc:
                    best_auc = auc
                    export_peft_safetensors(model, Path(args.output_dir), args.base_model, args.r, args.alpha, 0.05, targets)
                model.train()

    print(f"Done. Best val AUROC={best_auc:.4f}, saved PEFT adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
