#!/usr/bin/env python3
"""
Minimal offline Gradio WebUI (also Hugging Face Spaces compatible)
for the 0.5B Bilingual Academic AI-Text Detector.
"""
import os
import gradio as gr
from detect import BilingualAcademicDetector

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_ID = os.environ.get("ADAPTER_ID", "./hf_model_05b")
DETECTOR = None


def get_detector():
    global DETECTOR
    if DETECTOR is None:
        DETECTOR = BilingualAcademicDetector(base_model=BASE_MODEL, adapter_path=ADAPTER_ID)
    return DETECTOR


def analyze(text: str):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        return "Please paste one or more academic paragraphs (separated by blank lines).", []
    det = get_detector()
    preds = det.predict(paras)
    avg_p = sum(r["prob_ai"] for r in preds) / len(preds)
    flagged = sum(r["prediction"] for r in preds)
    summary = (
        f"**Paragraphs analyzed:** {len(paras)} | "
        f"**Mean P(AI):** {avg_p*100:.1f}% | "
        f"**Flagged (P >= 50%):** {flagged}/{len(paras)}\n\n"
        "> *Reference only: calibrated for academic prose self-checks and macro cohort trends, "
        "not as standalone proof of misconduct.*"
    )
    rows = [
        [i, f"{r['prob_ai']*100:.1f}%", r["verdict"], p[:120] + ("..." if len(p) > 120 else "")]
        for i, (p, r) in enumerate(zip(paras, preds), 1)
    ]
    return summary, rows


with gr.Blocks(title="AcadDetect-0.5B Bilingual") as demo:
    gr.Markdown(
        "# AcadDetect-0.5B (EN/ZH Bilingual Academic AI-Text Detector)\n"
        "Runs 100% locally offline on consumer GPUs (~1 GB VRAM) or CPU. "
        "Paste English or Chinese academic paragraphs separated by blank lines."
    )
    inp = gr.Textbox(lines=10, label="Academic Paragraphs (EN / ZH)", placeholder="Paste paragraphs here...")
    btn = gr.Button("Analyze Locally", variant="primary")
    out_md = gr.Markdown()
    out_tbl = gr.Dataframe(headers=["#", "P(AI)", "Verdict", "Preview"], interactive=False)
    btn.click(analyze, inputs=inp, outputs=[out_md, out_tbl])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
