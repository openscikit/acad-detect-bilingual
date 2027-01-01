#!/usr/bin/env python3
"""
Classical Pattern Recognition Baselines (Fisher LDA, Linear SVM, RBF-SVM, Shallow MLP)
over 20-D bilingual stylometric features + 20-D frozen Qwen2.5-0.5B dual-LM statistics
+ Char 1-3g TF-IDF / SVD-100.
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from transformers import AutoModelForCausalLM, AutoTokenizer


def bilingual_stylo(text: str) -> np.ndarray:
    n_ch = max(len(text), 1)
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)
    n_w = max(len(words), 1)
    sents = [s.strip() for s in re.split(r"[.!?。！？]+", text) if s.strip()]
    n_s = max(len(sents), 1)
    slens = [len(s) for s in sents] if sents else [n_ch]
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    upper = sum(1 for c in text if "A" <= c <= "Z")
    digits = sum(1 for c in text if c.isdigit())
    spaces = sum(1 for c in text if c.isspace())
    ttr = len(set(w.lower() for w in words)) / n_w
    hapax = sum(1 for w in set(words) if words.count(w) == 1) / n_w
    avg_wlen = float(np.mean([len(w) for w in words])) if words else 0.0
    long_w = sum(1 for w in words if len(w) >= 8) / n_w
    return np.array([
        math.log1p(n_ch), math.log1p(n_w), math.log1p(n_s),
        float(np.mean(slens)), float(np.std(slens)), float(np.max(slens)) / max(float(np.mean(slens)), 1.0),
        cjk / n_ch, latin / n_ch, upper / max(latin, 1), digits / n_ch, spaces / n_ch,
        (text.count(",") + text.count("，")) / n_s,
        (text.count(";") + text.count("；")) / n_s,
        (text.count(":") + text.count("：")) / n_s,
        (text.count("(") + text.count("（")) / n_s,
        (text.count("-") + text.count("—") + text.count("–")) / n_s,
        (text.count('"') + text.count("“") + text.count("”")) / n_s,
        ttr, hapax, avg_wlen + long_w,
    ], dtype=np.float32)


@torch.no_grad()
def extract_dual_lm_features(texts, tok, obs, perf, max_len=384):
    feats = np.zeros((len(texts), 20), dtype=np.float32)
    for i, text in enumerate(texts):
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to("cuda")
        if ids.shape[1] < 4:
            continue
        target = ids[:, 1:]
        out_o = obs(ids).logits[:, :-1, :].float()
        out_p = perf(ids).logits[:, :-1, :].float()
        lp_o, lp_p = F.log_softmax(out_o, dim=-1), F.log_softmax(out_p, dim=-1)
        p_o, p_p = lp_o.exp(), lp_p.exp()
        t_o = lp_o.gather(-1, target.unsqueeze(-1)).squeeze(-1).squeeze(0)
        t_p = lp_p.gather(-1, target.unsqueeze(-1)).squeeze(-1).squeeze(0)
        r_o = (out_o.squeeze(0) > out_o.squeeze(0).gather(-1, target.squeeze(0).unsqueeze(-1))).sum(dim=-1).float() + 1.0
        r_p = (out_p.squeeze(0) > out_p.squeeze(0).gather(-1, target.squeeze(0).unsqueeze(-1))).sum(dim=-1).float() + 1.0
        ent_o = -(p_o * lp_o).sum(dim=-1).squeeze(0)
        ent_p = -(p_p * lp_p).sum(dim=-1).squeeze(0)
        ce_op = -(p_p * lp_o).sum(dim=-1).squeeze(0)
        bino = -t_o.mean().item() / max(ce_op.mean().item(), 1e-6)
        m_o = (p_o * lp_o).sum(dim=-1).squeeze(0)
        v_o = ((p_o * (lp_o ** 2)).sum(dim=-1).squeeze(0) - m_o ** 2).clamp(min=1e-6)
        fd_self = ((t_o - m_o).mean() / (v_o.mean().sqrt() + 1e-6)).item()
        m_d = (p_p * lp_o).sum(dim=-1).squeeze(0)
        v_d = ((p_p * (lp_o ** 2)).sum(dim=-1).squeeze(0) - m_d ** 2).clamp(min=1e-6)
        fd_dual = ((t_o - m_d).mean() / (v_d.mean().sqrt() + 1e-6)).item()
        feats[i] = [
            t_o.mean().item(), t_p.mean().item(), t_o.mean().item() - t_p.mean().item(),
            t_o.std().item(), t_p.std().item(),
            -torch.log(r_o).mean().item(), -torch.log(r_p).mean().item(),
            (r_o <= 10).float().mean().item(), (r_o <= 100).float().mean().item(), (r_o <= 1000).float().mean().item(),
            ent_o.mean().item(), ent_o.std().item(), ent_p.mean().item(), ce_op.mean().item(),
            bino, fd_self, fd_dual,
            torch.quantile(t_o, 0.10).item(), torch.quantile(t_o, 0.50).item(), torch.quantile(t_o, 0.90).item(),
        ]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--obs_model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--perf_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()

    tr = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    te = [json.loads(l) for l in Path(args.test_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.perf_model)
    obs = AutoModelForCausalLM.from_pretrained(args.obs_model, dtype=torch.float16).to("cuda").eval()
    perf = AutoModelForCausalLM.from_pretrained(args.perf_model, dtype=torch.float16).to("cuda").eval()

    lm_tr = extract_dual_lm_features([r["text"] for r in tr], tok, obs, perf)
    lm_te = extract_dual_lm_features([r["text"] for r in te], tok, obs, perf)
    f40_tr = np.hstack([np.vstack([bilingual_stylo(r["text"]) for r in tr]), lm_tr])
    f40_te = np.hstack([np.vstack([bilingual_stylo(r["text"]) for r in te]), lm_te])

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, max_features=35000, sublinear_tf=True)
    Xc_tr, Xc_te = vec.fit_transform([r["text"] for r in tr]), vec.transform([r["text"] for r in te])
    svd = TruncatedSVD(n_components=100, random_state=42)
    sc40 = StandardScaler().fit(f40_tr)
    X40_tr, X40_te = sc40.transform(f40_tr), sc40.transform(f40_te)
    scj = StandardScaler().fit(np.hstack([svd.fit_transform(Xc_tr), f40_tr]))
    Xj_tr, Xj_te = scj.transform(np.hstack([svd.transform(Xc_tr), f40_tr])), scj.transform(np.hstack([svd.transform(Xc_te), f40_te]))

    y_tr = np.array([r["label"] for r in tr])
    y_te = np.array([r["label"] for r in te])

    suite = [
        ("Fisher LDA (40-D)", LinearDiscriminantAnalysis(), X40_tr, X40_te),
        ("Joint Linear SVM (Char+40-D)", CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=5000, random_state=42), cv=5), hstack([Xc_tr, csr_matrix(X40_tr * 0.25)]), hstack([Xc_te, csr_matrix(X40_te * 0.25)])),
        ("Joint RBF-SVM (SVD+40-D)", SVC(C=2.0, kernel="rbf", probability=True, random_state=42), Xj_tr, Xj_te),
        ("Joint Shallow MLP (SVD+40-D)", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=300, early_stopping=True, random_state=42), Xj_tr, Xj_te),
    ]
    for name, clf, Xtr, Xte in suite:
        clf.fit(Xtr, y_tr)
        p = clf.predict_proba(Xte)[:, 1]
        print(f"{name:32s} | AUROC = {roc_auc_score(y_te, p):.4f}")


if __name__ == "__main__":
    main()
