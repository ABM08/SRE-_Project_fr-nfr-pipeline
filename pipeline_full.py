#!/usr/bin/env python3
"""
OCR pipeline for SRS / UML / Use-Case images with post-OCR correction.

Features added:
 - Preprocessing: deskew, CLAHE contrast, denoise, sharpen
 - Region detection + box grouping
 - Post-OCR correction using pyspellchecker + rapidfuzz fuzzy scoring
 - Character-mapping (common OCR confusions)
 - Corpus-frequency boosting (prefers words seen elsewhere in dataset)
 - Outputs .txt/.json with original and corrected lines, and debug images

Dependencies:
 pip install pillow opencv-python pytesseract pandas numpy imutils pyspellchecker rapidfuzz

Tesseract: set tesseract_cmd on Windows if needed:
 pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
"""

import os
import re
import json
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict

import cv2
import numpy as np
import pytesseract
from PIL import Image
import pandas as pd
import imutils

# Spell correction & fuzzy
from spellchecker import SpellChecker
from rapidfuzz import fuzz

# If Tesseract not on PATH (Windows), uncomment & adjust:
# pytesseract.pytesseract.tesseract_cmd = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

# ========== CONFIG ==========
DATASET_FOLDER = Path("Dataset/Simple")
OUTPUT_FOLDER = Path("Generated_Texts")
DEBUG_FOLDER = OUTPUT_FOLDER / "debug"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
DEBUG_FOLDER.mkdir(parents=True, exist_ok=True)

TARGET_WIDTH = 1600           # resize width for OCR processing (higher = better char resolution)
OCR_PSM = 6                   # Tesseract PSM; experiment with 3/6/11
MIN_CONFIDENCE = 30           # confidence threshold for boxes
MERGE_LINE_GAP = 10
SAVE_DEBUG_IMAGES = True

# Correction thresholds / weights
MIN_WORD_LEN_TO_CORRECT = 3    # don't try to correct 1-2 char tokens
SIMILARITY_WEIGHT = 0.6        # how much weight to put on string similarity
FREQ_WEIGHT = 0.4              # how much weight to put on corpus frequency
MIN_IMPROVEMENT_SCORE = 0.15   # require improvement above this to replace original

# Common OCR character mapping to try first (leets/confusions)
CHAR_MAP = {
    '@': 'a',
    '0': 'o',
    '1': 'l',  # careful: '1' could be 'i' in some fonts
    '5': 's',
    '$': 's',
    '€': 'e',
    '|': 'l',
    '¡': 'i',
    '¢': 'c',
    '©': 'c'
}

# NLU heuristics (reuse earlier rules)
FR_VERBS = ["shall", "must", "will", "should", "allow", "create", "delete", "update",
            "generate", "register", "login", "logout", "submit", "send", "receive",
            "retrieve", "store", "search", "view", "approve", "reject", "assign",
            "upload", "download", "export", "import", "add"]
ACTOR_PATTERNS = [r"\bas a\b", r"\buser\b", r"\badmin\b", r"\bsystem\b", r"\bactor\b", r"\bclient\b"]
NFR_PATTERNS = [r"\bseconds?\b", r"\bms\b", r"\bmilliseconds?\b", r"\bthroughput\b",
                r"\blatency\b", r"\bavailability\b", r"\bscalab", r"\bperformance\b",
                r"\bhandle(s)? \d+", r"\bevents per minute\b", r"\breliabil", r"\bsecure"]

ACTOR_RE = re.compile("|".join(ACTOR_PATTERNS), flags=re.I)
NFR_RE = re.compile("|".join(NFR_PATTERNS), flags=re.I)
FR_VERB_RE = re.compile("|".join([re.escape(v) for v in FR_VERBS]), flags=re.I)

# ========== Spellchecker init ==========
spell = SpellChecker()  # uses english frequency dictionary by default

# ============================
# ----- Image utilities -----
# ============================
def load_and_resize(path: Path, width: int = TARGET_WIDTH) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    h, w = img.shape[:2]
    if w != width:
        scale = width / float(w)
        img = cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img

def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def enhance_contrast_clahe(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    return clahe.apply(gray)

def denoise(img: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(img, 3)

def sharpen(img: np.ndarray) -> np.ndarray:
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(img, -1, kernel)

def deskew_image(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150)
    coords = np.column_stack(np.where(edges > 0))
    if len(coords) < 10:
        return gray
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

# ================
# OCR helpers
# ================
def ocr_image_with_data(gray: np.ndarray, psm: int = OCR_PSM) -> List[Dict]:
    pil = Image.fromarray(gray)
    config = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT, config=config)
    results = []
    n = len(data['text'])
    for i in range(n):
        txt = data['text'][i].strip()
        if txt == "":
            continue
        try:
            conf = int(float(data['conf'][i]))
        except:
            conf = -1
        results.append({
            "text": txt,
            "conf": conf,
            "left": data['left'][i],
            "top": data['top'][i],
            "width": data['width'][i],
            "height": data['height'][i]
        })
    return results

def filter_confident_boxes(boxes: List[Dict], min_conf: int = MIN_CONFIDENCE) -> List[Dict]:
    return [b for b in boxes if b['conf'] >= min_conf]

def group_boxes_into_lines(boxes: List[Dict], vertical_gap: int = MERGE_LINE_GAP) -> List[Dict]:
    boxes = sorted(boxes, key=lambda b: (b['top'], b['left']))
    lines = []
    for b in boxes:
        placed = False
        for ln in lines:
            if abs(b['top'] - ln['top']) <= vertical_gap or (b['top'] < ln['top'] + ln['height'] + vertical_gap and ln['top'] < b['top'] + b['height'] + vertical_gap):
                ln['parts'].append(b)
                ln['left'] = min(ln['left'], b['left'])
                ln['right'] = max(ln.get('right', ln['left'] + ln['width']), b['left'] + b['width'])
                ln['top'] = min(ln['top'], b['top'])
                ln['height'] = max(ln['height'], b['height'])
                placed = True
                break
        if not placed:
            lines.append({
                'parts': [b],
                'left': b['left'],
                'top': b['top'],
                'width': b['width'],
                'height': b['height']
            })
    out_lines = []
    for ln in lines:
        parts = sorted(ln['parts'], key=lambda p: p['left'])
        text = " ".join(p['text'] for p in parts)
        conf = int(sum(p['conf'] for p in parts) / max(1, len(parts)))
        out_lines.append({
            'text': text,
            'conf': conf,
            'left': ln['left'],
            'top': ln['top'],
            'width': ln['right'] - ln['left'] if 'right' in ln else ln['width'],
            'height': ln['height']
        })
    out_lines = sorted(out_lines, key=lambda x: x['top'])
    return out_lines

# ================
# Diagram helpers
# ================
def detect_shape_contours(img_gray: np.ndarray, orig_color: np.ndarray) -> List[Tuple[int,int,int,int]]:
    blurred = cv2.GaussianBlur(img_gray, (5,5), 0)
    _, thr = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(thr)
    contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h, w = img_gray.shape[:2]
    for c in contours:
        area = cv2.contourArea(c)
        if area < 200:
            continue
        x,y,ww,hh = cv2.boundingRect(c)
        if ww < 20 or hh < 10 or ww > w*0.95 or hh > h*0.95:
            continue
        boxes.append((x, y, ww, hh))
    boxes = merge_overlapping_boxes(boxes, overlap_thresh=0.3)
    return boxes

def merge_overlapping_boxes(boxes: List[Tuple[int,int,int,int]], overlap_thresh=0.3) -> List[Tuple[int,int,int,int]]:
    if not boxes:
        return []
    boxes_np = np.array(boxes)
    x1 = boxes_np[:,0]
    y1 = boxes_np[:,1]
    x2 = x1 + boxes_np[:,2]
    y2 = y1 + boxes_np[:,3]
    areas = (x2 - x1) * (y2 - y1)
    idxs = np.argsort(y1)
    pick = []
    while len(idxs) > 0:
        i = idxs[0]
        pick.append(i)
        rest = idxs[1:]
        suppress = []
        for j in rest:
            xx1 = max(x1[i], x1[j])
            yy1 = max(y1[i], y1[j])
            xx2 = min(x2[i], x2[j])
            yy2 = min(y2[i], y2[j])
            w = max(0, xx2 - xx1)
            h = max(0, yy2 - yy1)
            inter = w*h
            overlap = inter / float(areas[j] + 1e-6)
            if overlap > overlap_thresh:
                suppress.append(j)
        idxs = np.array([k for k in idxs if k not in ([i] + suppress)])
    merged = []
    for i in pick:
        merged.append((int(x1[i]), int(y1[i]), int(x2[i]-x1[i]), int(y2[i]-y1[i])))
    return merged

# ============================
# Correction helpers
# ============================
token_re = re.compile(r"\b[\w']+\b")  # tokenization: words and contractions

def apply_char_map(token: str) -> str:
    """Apply CHAR_MAP substitutions (quick heuristic before spell correction)."""
    s = token
    for a,b in CHAR_MAP.items():
        if a in s:
            s = s.replace(a, b)
    return s

def is_probably_word(token: str) -> bool:
    """Return True if token looks like a normal word (letters or digits + letters)."""
    if len(token) < 1:
        return False
    # If token contains any letters, consider it candidate
    return bool(re.search(r"[A-Za-z]", token))

def candidate_score(orig: str, candidate: str, corpus_freq: Dict[str,int], max_freq: int) -> float:
    """Combine fuzzy similarity and corpus frequency into a 0..1 score."""
    sim = fuzz.ratio(orig.lower(), candidate.lower()) / 100.0  # 0..1
    freq = (corpus_freq.get(candidate.lower(), 0) / max_freq) if max_freq>0 else 0.0
    score = SIMILARITY_WEIGHT * sim + FREQ_WEIGHT * freq
    return score

def correct_token(token: str, corpus_freq: Dict[str,int], max_freq: int) -> Tuple[str, bool, List[str]]:
    """
    Try to correct token.
    Returns (corrected_token, changed_flag, reasons)
    """
    reasons = []
    orig = token
    # Skip very short tokens
    if len(re.sub(r"[^A-Za-z]", "", orig)) < MIN_WORD_LEN_TO_CORRECT:
        return orig, False, ["too_short"]

    # quick char mapping first
    mapped = apply_char_map(orig)
    if mapped != orig:
        reasons.append(f"mapped:{orig}->{mapped}")

    # If mapped is already a known word, accept it
    lower_mapped = mapped.lower()
    if lower_mapped in spell:
        return mapped, (mapped != orig), reasons + ["in_dictionary_after_map"]

    # if token (or mapped) is in dictionary, accept
    if orig.lower() in spell:
        return orig, False, ["original_in_dictionary"]

    # Build candidate set using spellchecker and also common close words
    candidates = set()
    # suggested by pyspellchecker
    try:
        cand_sp = spell.candidates(mapped)
        candidates.update(cand_sp)
    except Exception:
        pass

    # ensure we include correction() (most probable)
    try:
        corr = spell.correction(mapped)
        if corr:
            candidates.add(corr)
    except Exception:
        pass

    # As a fallback, include some near words from the vocabulary using fuzzy matching:
    # Instead of scanning all vocabulary (very large), check top N frequent words that are similar:
    # We'll query some frequent words from spell.word_frequency (if available)
    # Try to access the internal word_frequency to get top words
    top_vocab = []
    try:
        # spell.word_frequency.top_n_list(n) exists in newer versions
        top_vocab = spell.word_frequency.top_n_list(1000)
    except Exception:
        try:
            # fallback: iterate some known words (not ideal)
            top_vocab = []
        except Exception:
            top_vocab = []

    # Use fuzzy to extract a few close from top_vocab
    if top_vocab:
        for w in top_vocab[:500]:
            if fuzz.ratio(mapped.lower(), w.lower()) >= 70:
                candidates.add(w)

    # If no candidates, just return original
    if not candidates:
        return orig, False, reasons + ["no_candidates"]

    # Score candidates
    max_freq_local = max_freq if max_freq>0 else 1
    scored = []
    for c in candidates:
        sc = candidate_score(mapped, c, corpus_freq, max_freq_local)
        scored.append((sc, c))
    scored.sort(reverse=True)
    best_score, best_candidate = scored[0]

    # Score for original (to check whether candidate is strictly better)
    orig_score = candidate_score(mapped, orig, corpus_freq, max_freq_local)

    # If candidate is meaningfully better, accept; else leave original
    if best_score - orig_score >= MIN_IMPROVEMENT_SCORE:
        return best_candidate, True, reasons + [f"chosen:{best_candidate}", f"score:{best_score:.3f}"]
    else:
        return orig, False, reasons + [f"best_candidate:{best_candidate}", f"best_score:{best_score:.3f}", f"orig_score:{orig_score:.3f}"]

# ============================
# NLU classification
# ============================
def classify_text_line(line: str) -> Tuple[str, float, List[str]]:
    reasons = []
    score = 0.0
    s = line.strip()
    low = s.lower()

    if not s:
        return "NFR", 0.0, ["empty"]

    if re.search(r"\b\d+\s*(seconds?|ms|milliseconds?|events per minute|qps|rps|%|uptime)\b", low):
        reasons.append("numeric_constraint")
        score -= 0.8

    if NFR_RE.search(low):
        reasons.append("nfr_keyword")
        score -= 0.6

    if FR_VERB_RE.search(low):
        reasons.append("fr_verb")
        score += 1.0
    if ACTOR_RE.search(low):
        reasons.append("actor_mention")
        score += 0.8

    if re.search(r"\b(system|the system|user|an actor)\b.*\b(shall|must|will|should)\b", low):
        reasons.append("actor_shall_pattern")
        score += 1.2

    if len(s.split()) <= 4 and re.search(r"\b(add|login|search|retrieve|register|delete|create|generate)\b", low):
        reasons.append("short_action_label")
        score += 0.9

    label = "FR" if score > 0 else "NFR"
    return label, score, reasons

# ============================
# Pipeline: process one image
# ============================
def process_image(path: Path, global_corpus_freq: Dict[str,int], max_freq: int):
    print(f"Processing: {path.name}")
    img_color = load_and_resize(path)
    gray0 = to_gray(img_color)
    gray = enhance_contrast_clahe(gray0)
    gray = denoise(gray)
    gray = sharpen(gray)
    gray = deskew_image(gray)

    raw_boxes = ocr_image_with_data(gray, psm=OCR_PSM)
    boxes = filter_confident_boxes(raw_boxes, MIN_CONFIDENCE)
    grouped_lines = group_boxes_into_lines(boxes, vertical_gap=MERGE_LINE_GAP)

    # shape detection and OCR in shapes
    shape_boxes = detect_shape_contours(gray, img_color)
    shape_texts = []
    for (x,y,w,h) in shape_boxes:
        crop = gray[y:y+h, x:x+w]
        data = pytesseract.image_to_data(Image.fromarray(crop), output_type=pytesseract.Output.DICT, config=f"--oem 3 --psm {OCR_PSM}")
        parts = []
        for i, txt in enumerate(data['text']):
            t = txt.strip()
            if t == "":
                continue
            try:
                conf = int(float(data['conf'][i]))
            except:
                conf = -1
            if conf < 10:
                continue
            left = x + int(data['left'][i])
            top = y + int(data['top'][i])
            parts.append({"text": t, "conf": conf, "left": left, "top": top, "width": int(data['width'][i]), "height": int(data['height'][i])})
        if parts:
            shape_texts.extend(parts)

    all_boxes = boxes.copy()
    seen = {(b['text'].lower(), b['left'], b['top']) for b in all_boxes}
    for p in shape_texts:
        key = (p['text'].lower(), p['left'], p['top'])
        if key not in seen:
            all_boxes.append(p)
            seen.add(key)

    lines = group_boxes_into_lines(all_boxes, vertical_gap=MERGE_LINE_GAP)
    if not lines:
        fallback = pytesseract.image_to_string(Image.fromarray(gray), config=f"--oem 3 --psm {OCR_PSM}")
        lines = [{"text": l.strip(), "conf": 0, "left":0, "top":i*15, "width":0, "height":12} for i,l in enumerate([x for x in fallback.splitlines() if x.strip()])]

    # Correct lines: token-level correction with corpus freq
    corrected_line_items = []
    for ln in lines:
        text = ln['text']
        tokens = token_re.findall(text)
        corrected_tokens = []
        token_reasons = []
        for tok in tokens:
            # only attempt correction if token looks like a word
            if not is_probably_word(tok):
                corrected_tokens.append(tok)
                token_reasons.append((tok, tok, False, ["not_word"]))
                continue
            corrected, changed, reasons = correct_token(tok, global_corpus_freq, max_freq)
            corrected_tokens.append(corrected)
            token_reasons.append((tok, corrected, changed, reasons))
        # rebuild corrected line: naive replace tokens preserving non-token separators
        def repl(match):
            return corrected_tokens.pop(0)
        corrected_text = token_re.sub(repl, text)
        # classify both original and corrected
        label_orig, score_orig, reasons_orig = classify_text_line(text)
        label_corr, score_corr, reasons_corr = classify_text_line(corrected_text)
        item = {
            "original_text": text,
            "corrected_text": corrected_text,
            "conf": ln.get('conf', 0),
            "left": ln.get('left', 0),
            "top": ln.get('top', 0),
            "width": ln.get('width', 0),
            "height": ln.get('height', 0),
            "label_original": label_orig,
            "score_original": score_orig,
            "label_corrected": label_corr,
            "score_corrected": score_corr,
            "token_corrections": token_reasons
        }
        corrected_line_items.append(item)

    # Prepare FR/NFR lists based on corrected text
    fr_list = [it['corrected_text'] for it in corrected_line_items if it['label_corrected'] == "FR"]
    nfr_list = [it['corrected_text'] for it in corrected_line_items if it['label_corrected'] == "NFR"]

    # Save outputs
    base = OUTPUT_FOLDER / path.stem
    txt_path = base.with_suffix(".txt")
    json_path = base.with_suffix(".json")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Original Lines (OCR):\n")
        for it in corrected_line_items:
            f.write(it['original_text'] + "\n")
        f.write("\nCorrected Lines (after spell/fuzzy correction):\n")
        for it in corrected_line_items:
            f.write(it['corrected_text'] + "\n")
        f.write("\nFunctional Requirements (FR) [from corrected text]:\n")
        if fr_list:
            for fr in fr_list: f.write("- " + fr + "\n")
        else:
            f.write("(none detected)\n")
        f.write("\nNon-Functional Requirements (NFR) [from corrected text]:\n")
        if nfr_list:
            for nfr in nfr_list: f.write("- " + nfr + "\n")
        else:
            f.write("(none detected)\n")
        f.write("\nCorrections detail (original -> corrected) and reasons:\n")
        for it in corrected_line_items:
            f.write(f"ORIG: {it['original_text']}\nCORR: {it['corrected_text']}\n")
            for tok_orig, tok_corr, changed, reasons in it['token_corrections']:
                f.write(f"  token: '{tok_orig}' -> '{tok_corr}' changed={changed} reasons={reasons}\n")
            f.write("\n")

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({
            "image": path.name,
            "lines": corrected_line_items,
            "fr_list": fr_list,
            "nfr_list": nfr_list,
            "processed_at": datetime.utcnow().isoformat() + "Z"
        }, jf, indent=2, ensure_ascii=False)

    # Debug image
    if SAVE_DEBUG_IMAGES:
        vis = img_color.copy()
        for it in corrected_line_items:
            x = int(it['left']); y = int(it['top']); w = int(it.get('width', 60)); h = int(it.get('height', 20))
            cv2.rectangle(vis, (x,y), (x+w, y+h), (0,255,0), 2)
            labeltxt = it['corrected_text'][:48]
            cv2.putText(vis, labeltxt, (x, max(10,y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255), 1, cv2.LINE_AA)
        for (x,y,w,h) in shape_boxes:
            cv2.rectangle(vis, (x,y), (x+w, y+h), (255,0,0), 2)
        debug_path = DEBUG_FOLDER / f"{path.stem}_debug.png"
        cv2.imwrite(str(debug_path), vis)

    return {
        "image": path.name,
        "num_lines": len(corrected_line_items),
        "num_FR": len(fr_list),
        "num_NFR": len(nfr_list),
        "txt": str(txt_path),
        "json": str(json_path)
    }

# ============================
# Run on dataset with corpus freq build
# ============================
def build_corpus_frequency(paths: List[Path]) -> Tuple[Dict[str,int], int]:
    freq = {}
    for p in paths:
        # quick OCR (psm 6) to gather words (not perfect, but enough for frequency)
        try:
            img = load_and_resize(p)
            gray = to_gray(img)
            gray = enhance_contrast_clahe(gray)
            gray = denoise(gray)
            gray = sharpen(gray)
            gray = deskew_image(gray)
            text = pytesseract.image_to_string(Image.fromarray(gray), config=f"--oem 3 --psm {OCR_PSM}")
            tokens = token_re.findall(text)
            for t in tokens:
                if is_probably_word(t):
                    freq[t.lower()] = freq.get(t.lower(), 0) + 1
        except Exception as e:
            print(f"Warning building corpus freq for {p.name}: {e}")
    max_freq = max(freq.values()) if freq else 0
    return freq, max_freq

def run_all():
    imgs = sorted([p for p in DATASET_FOLDER.glob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]])
    if not imgs:
        print("No images found in", DATASET_FOLDER)
        return

    print("Building corpus frequencies from dataset (helps correction choose commonly-seen words)...")
    corpus_freq, max_freq = build_corpus_frequency(imgs)
    print(f"Corpus size (unique tokens): {len(corpus_freq)}; max_freq={max_freq}")

    rows = []
    for p in imgs:
        try:
            info = process_image(p, corpus_freq, max_freq)
            rows.append(info)
        except Exception as e:
            print(f"Error processing {p.name}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FOLDER / "summary.csv", index=False)
    print("Done. Outputs in", OUTPUT_FOLDER)

if __name__ == "__main__":
    run_all()
