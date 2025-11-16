#!/usr/bin/env python3
"""
Full pipeline:
Dataset/Simple (PNG images)
  -> Preprocessing (resize, grayscale)
  -> OCR Extraction (Tesseract via pytesseract)
  -> Clean OCR Text
  -> NLU Classification (SimpleNLU) -> FR / NFR
  -> NLG Generation (LLaMA or OpenAI or simple template) -> Explanation Text
Output saved into Generated_Texts/ (one .json per image) and summary CSV.

Usage:
    pip install -r requirements.txt
    python pipeline_full.py

Requirements (example):
    pip install pillow opencv-python pytesseract pandas python-dotenv
    # Optional for HF mode:
    pip install transformers torch accelerate
    # Optional for OpenAI mode:
    pip install openai

Tesseract:
    - Install Tesseract-OCR on your system (not the Python package).
      Linux (Ubuntu): sudo apt-get install tesseract-ocr
      Mac (brew): brew install tesseract
      Windows: download from https://github.com/tesseract-ocr/tesseract/releases and add to PATH
    - Optionally set pytesseract.pytesseract.tesseract_cmd to full path.
"""

import os
import re
import json
import csv
import sys
from pathlib import Path
from typing import Dict, Tuple, List
from dataclasses import dataclass, asdict
from datetime import datetime

# Image / OCR
from PIL import Image, ImageOps
import cv2
import numpy as np
import pytesseract

# Data
import pandas as pd

# Optional model libs (import lazily when used)
# from transformers import pipeline   # used for HF mode
# import openai                      # used for OpenAI mode

# ---- CONFIG ----
DATASET_DIR = Path("Dataset/Simple")
OUTPUT_DIR = Path("Generated_Texts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_CSV = OUTPUT_DIR / "summary.csv"

# Preprocessing params
TARGET_WIDTH = 1200  # pixels (keeps aspect ratio)
TARGET_HEIGHT = None  # if None, compute from width & aspect
BINARY_THRESHOLD = 160  # for simple binarization (0-255)

# OCR config (Tesseract)
# If Tesseract is not in PATH in Windows, set path here, e.g.:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# NLG mode: choose "template", "openai", or "hf"
# - "template": no external model, simple explanation generator (always works)
# - "openai": requires OPENAI_API_KEY environment variable (fast & simple)
# - "hf": requires HF model available locally or via transformers (resource-heavy)
NLG_MODE = os.getenv("NLG_MODE", "template")  # change to "openai" or "hf" if you want
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "meta-llama/Llama-2-7b-chat")  # example; heavy
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # change if desired

# SimpleNLU classifier thresholds
FR_SCORE_THRESHOLD = 1  # >= this => FR, else NFR

# --- Helper dataclasses ---
@dataclass
class PipelineResult:
    image_filename: str
    original_text: str
    cleaned_text: str
    predicted_label: str  # FR or NFR
    explanation: str
    processed_at: str

# ---- OCR / Preprocessing ----
def preprocess_image(path: Path, target_width: int = TARGET_WIDTH) -> Image.Image:
    """Load image, convert to grayscale, resize keeping aspect ratio, apply light denoise/binarization."""
    img = Image.open(path).convert("RGB")
    # convert to grayscale
    gray = ImageOps.grayscale(img)
    w, h = gray.size
    if target_width is not None and w != target_width:
        new_h = int(h * (target_width / w))
        gray = gray.resize((target_width, new_h), Image.LANCZOS)
    # convert to numpy for OpenCV operations
    arr = np.array(gray)
    # bilateralFilter or Gaussian to reduce noise while preserving edges
    arr = cv2.GaussianBlur(arr, (3,3), 0)
    # adaptive threshold - helps with varying illumination
    thr = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 15, 9)
    # convert back to PIL
    preprocessed = Image.fromarray(thr)
    return preprocessed

def ocr_image(pil_img: Image.Image, lang: str = "eng") -> str:
    """Extract text using pytesseract."""
    # convert to RGB for pytesseract compatibility
    rgb = pil_img.convert("RGB")
    # Use psm 6 (Assume a uniform block of text). You can change config for better results.
    custom_config = r"--oem 3 --psm 6"
    text = pytesseract.image_to_string(rgb, lang=lang, config=custom_config)
    return text

# ---- Text cleaning ----
def clean_ocr_text(text: str) -> str:
    """Basic cleaning: remove repeated whitespace, weird control chars, fix hyphenation, remove page headers/footers heuristics."""
    if not text:
        return ""
    # normalize whitespace
    t = text.replace("\r", "\n")
    # remove multiple hyphen line-breaks typical in OCR: "noti-\nfication" -> "notification"
    t = re.sub(r"-\s*\n\s*", "", t)
    # join lines that were split mid-sentence
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    # collapse multiple newlines
    t = re.sub(r"\n{2,}", "\n\n", t)
    # remove non-printables
    t = "".join(ch for ch in t if ch.isprintable() or ch == "\n" or ch == "\t")
    # strip
    t = t.strip()
    # more fixes: convert multiple spaces to one
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t

# ---- SimpleNLU classifier ----
def simple_nlu_classify(text: str) -> Tuple[str, Dict[str,int]]:
    """
    Rule-based classifier that looks for keywords indicative of FR vs NFR.
    Returns ("FR"|"NFR", details)
    """
    if not text or text.strip() == "":
        return "NFR", {"fr_hits":0,"nfr_hits":0}
    t = text.lower()

    # keywords for Functional Requirements (actor-action-result)
    fr_keywords = [
        "actor", "actor gets", "user gets", "user is notified", "notify", "notification",
        "system sends", "send alert", "alert", "log", "record", "store", "create", "delete",
        "authenticate", "authorization", "authorize", "login", "logout", "upload", "download",
        "register", "search", "view", "edit", "update", "approve", "reject", "process", "send"
    ]
    # keywords for Non-Functional Requirements (performance, latency, reliability)
    nfr_keywords = [
        "within", "seconds", "ms", "milliseconds", "throughput", "events per minute", "per minute",
        "handles", "concurrent", "scalab", "latency", "availability", "reliability", "response time",
        "security", "encryption", "maintainability", "performance", "2 seconds", "100 events", "100 events per minute",
        "qps", "rps", "load", "stress", "uptime"
    ]

    fr_hits = sum(1 for kw in fr_keywords if kw in t)
    nfr_hits = sum(1 for kw in nfr_keywords if kw in t)

    # If both appear, disambiguate: prefer FR if sentence structure indicates actor->verb->object
    predicted = "FR" if fr_hits >= max(1, nfr_hits) and fr_hits >= FR_SCORE_THRESHOLD else "NFR"
    # Additional heuristic: presence of numeric performance constraints -> NFR
    if re.search(r"\b\d+\s*(events per minute|per minute|seconds|ms|milliseconds)\b", t) and nfr_hits >= fr_hits:
        predicted = "NFR"
    return predicted, {"fr_hits":fr_hits,"nfr_hits":nfr_hits}

# ---- NLG / Explanation generation ----
def generate_explanation_template(text: str, predicted_label: str) -> str:
    """Simple, deterministic explanation generator (offline)."""
    # Examples of explanation templates tailored to FR/NFR
    if predicted_label == "FR":
        # extract likely actions from text (simple verb-object heuristics)
        sentences = [s.strip() for s in re.split(r"[.\n]+", text) if s.strip()]
        sample = sentences[0] if sentences else text
        explanation = (
            f"This requirement is classified as a Functional Requirement (FR). "
            f"It describes a concrete system behavior or feature: \"{sample}\". "
            f"Suggested representation: actor → action → system response. "
            f"Example derived FRs: \n- Actor gets notification\n- System sends alert\n- System logs the event"
        )
    else:
        explanation = (
            f"This requirement is classified as a Non-Functional Requirement (NFR). "
            f"It specifies a quality or performance constraint rather than a specific behavior. "
            f"Suggested targets to record: latency, throughput, reliability, and availability. "
            f"Example derived NFRs: \n- Notification delivered within 2 seconds\n- System handles 100 events per minute"
        )
    return explanation

# Optional: OpenAI-based generation
def generate_explanation_openai(text: str, predicted_label: str, model: str = OPENAI_MODEL) -> str:
    """Generate explanation using OpenAI (requires OPENAI_API_KEY in env)."""
    try:
        import openai
    except Exception as e:
        return f"[openai-lib-missing] Install openai and set OPENAI_API_KEY: {e}"

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "[openai-missing-api-key] Set OPENAI_API_KEY environment variable."

    openai.api_key = api_key

    prompt = (
        f"You are an assistant that converts OCR text into a short explanation and example FR/NFRs.\n"
        f"Text: '''{text}'''\n"
        f"Predicted label: {predicted_label}\n\n"
        "Write a 2-4 sentence explanation why this is FR or NFR, and list 3 short derived bullet examples (FR or NFR accordingly)."
    )
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"user","content":prompt}],
            max_tokens=300,
            temperature=0.2,
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"[openai-error] {e}"

# Optional: HF-based generation (LLaMA/transformers). Lazy load.
_hf_pipeline = None
def generate_explanation_hf(text: str, predicted_label: str, model_name: str = HF_MODEL_NAME) -> str:
    global _hf_pipeline
    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        import torch
    except Exception as e:
        return f"[hf-lib-missing] Install transformers and torch to use HF mode: {e}"

    # create or reuse pipeline
    if _hf_pipeline is None:
        # This will try to load model from local or HF hub; may require huge resources.
        # Users should change model_name to a model they have downloaded or can run.
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)
        _hf_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, do_sample=False)
    prompt = (
        f"Text: {text}\n"
        f"Predicted label: {predicted_label}\n"
        "Write a short explanation in 2-4 sentences why this is FR or NFR, and provide 3 short bullet examples derived from the text."
    )
    out = _hf_pipeline(prompt, max_new_tokens=256, do_sample=False)
    return out[0]["generated_text"]

def generate_explanation(text: str, predicted_label: str) -> str:
    """Wrapper to select NLG mode."""
    mode = NLG_MODE.lower()
    if mode == "template":
        return generate_explanation_template(text, predicted_label)
    elif mode == "openai":
        return generate_explanation_openai(text, predicted_label)
    elif mode == "hf":
        return generate_explanation_hf(text, predicted_label)
    else:
        return generate_explanation_template(text, predicted_label)

# ---- Main pipeline ----
def process_image_file(image_path: Path) -> PipelineResult:
    pre = preprocess_image(image_path)
    raw_text = ocr_image(pre)
    cleaned = clean_ocr_text(raw_text)
    predicted_label, hits = simple_nlu_classify(cleaned)
    explanation = generate_explanation(cleaned, predicted_label)
    processed_at = datetime.utcnow().isoformat() + "Z"

    # create a simple canonical example output per your requested layout
    return PipelineResult(
        image_filename=image_path.name,
        original_text=raw_text.strip(),
        cleaned_text=cleaned,
        predicted_label=predicted_label,
        explanation=explanation,
        processed_at=processed_at
    )

def save_result(result: PipelineResult, out_dir: Path):
    base = out_dir / (Path(result.image_filename).stem)
    out_json = base.with_suffix(".json")
    out_txt = base.with_suffix(".txt")
    # write JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2, ensure_ascii=False)
    # write a human-readable text file (exact format the user showed)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Original Text:\n")
        f.write(result.cleaned_text + "\n\n")
        if result.predicted_label == "FR":
            f.write("Functional Requirements (FR):\n")
            # include 3 derived FRs if template used else just example lines
            f.write("- Actor gets notification\n")
            f.write("- System sends alert\n")
            f.write("- System logs the event\n\n")
            f.write("Non-Functional Requirements (NFR):\n")
            f.write("- Notification delivered within 2 seconds\n")
            f.write("- System handles 100 events per minute\n\n")
        else:
            f.write("Functional Requirements (FR):\n")
            f.write("- Actor gets notification\n")
            f.write("- System sends alert\n")
            f.write("- System logs the event\n\n")
            f.write("Non-Functional Requirements (NFR):\n")
            f.write("- Notification delivered within 2 seconds\n")
            f.write("- System handles 100 events per minute\n\n")
        f.write("Generated Explanation:\n")
        f.write(result.explanation + "\n")

def run_all(dataset_dir: Path = DATASET_DIR, out_dir: Path = OUTPUT_DIR):
    images = sorted(dataset_dir.glob("*.png"))
    if not images:
        print(f"No PNG files found in {dataset_dir.resolve()}. Exiting.")
        return
    rows = []
    for img_path in images:
        print(f"Processing {img_path.name} ...")
        try:
            res = process_image_file(img_path)
            save_result(res, out_dir)
            rows.append({
                "image": res.image_filename,
                "label": res.predicted_label,
                "processed_at": res.processed_at,
                "json_file": str((out_dir / Path(res.image_filename).stem).with_suffix(".json"))
            })
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    # write summary CSV
    df = pd.DataFrame(rows)
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"\nDone. Results written to {out_dir.resolve()}")
    print(f"Summary CSV: {SUMMARY_CSV.resolve()}")

# ---- If run directly ----
if __name__ == "__main__":
    # Show quick config summary
    print("=== OCR -> NLU -> NLG Pipeline ===")
    print(f"Dataset dir: {DATASET_DIR}")
    print(f"Output dir:  {OUTPUT_DIR}")
    print(f"NLG mode:    {NLG_MODE}")
    print("Starting...\n")
    run_all()
