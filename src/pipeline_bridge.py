"""
Phase 4 — End-to-End Pipeline Bridge
======================================
Connects the CV layout model → Sarvam OCR → IAST transliteration → ByT5
lemmatization into a single inference pipeline.

Flow:
  1. Load trained best.pt layout model
  2. Run detection on an unseen page image
  3. Sort mula/tika boxes in top-to-bottom reading order
  4. Crop each region, OCR via Sarvam Vision
  5. Transliterate Devanagari → IAST
  6. Batch-lemmatize via ByT5 (chronbmm/sanskrit5-multitask, 'L' prefix)
  7. Save structured JSON (mula_lemmas + tika_lemmas) for Phase 5

Usage:
    python src/pipeline_bridge.py --image data/raw_images/bhatti_001.jpg
    python src/pipeline_bridge.py --image <path> --weights outputs/cv_runs/sanskrit_layout/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import httpx
import numpy as np

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ── Load .env ────────────────────────────────────────────────────────────────
def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

_load_dotenv(PROJECT_ROOT / ".env")

# ── Constants ────────────────────────────────────────────────────────────────
LAYOUT_CLASSES = ["mula", "tika", "header", "page_number", "footnote"]
BYT5_LEMMA_PREFIX = "L"
DEFAULT_WEIGHTS = PROJECT_ROOT / "outputs" / "cv_runs" / "sanskrit_layout" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "bridge"


# ════════════════════════════════════════════════════════════════════════════
# 1. LAYOUT DETECTION
# ════════════════════════════════════════════════════════════════════════════

def detect_layout(image_path: Path, weights: Path, imgsz: int = 1024,
                  conf: float = 0.25) -> list[dict]:
    """Run YOLO layout detection, return list of dicts with class/box/conf.

    Each dict: {"class": str, "bbox_xyxy": [x1,y1,x2,y2], "conf": float}
    """
    from ultralytics import YOLO

    print(f"\n[DLA] Loading model: {weights}")
    model = YOLO(str(weights))

    print(f"[DLA] Running inference on {image_path.name}  (imgsz={imgsz}, conf={conf})")
    results = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        save=False,
        verbose=False,
    )

    detections: list[dict] = []
    for r in results:
        boxes = r.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            cls_name = LAYOUT_CLASSES[cls_id] if cls_id < len(LAYOUT_CLASSES) else f"class_{cls_id}"
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            detections.append({
                "class": cls_name,
                "bbox_xyxy": [round(x1), round(y1), round(x2), round(y2)],
                "conf": round(float(boxes.conf[i]), 4),
            })

    print(f"[DLA] Detected {len(detections)} regions:")
    for d in detections:
        print(f"  {d['class']:15s}  conf={d['conf']:.3f}  bbox={d['bbox_xyxy']}")

    return detections


def sort_reading_order(detections: list[dict]) -> list[dict]:
    """Sort detections in top-to-bottom reading order (by y-midpoint, then x)."""
    def sort_key(d: dict):
        x1, y1, x2, y2 = d["bbox_xyxy"]
        return ((y1 + y2) / 2, (x1 + x2) / 2)
    return sorted(detections, key=sort_key)


def filter_classes(detections: list[dict], classes: set[str]) -> list[dict]:
    """Keep only detections whose class is in *classes*."""
    return [d for d in detections if d["class"] in classes]


# ════════════════════════════════════════════════════════════════════════════
# 2. REGION CROPPING
# ════════════════════════════════════════════════════════════════════════════

def crop_region(image: np.ndarray, bbox_xyxy: list[int], pad: int = 3) -> np.ndarray:
    """Crop a bounding-box region from the image with optional padding."""
    h, w = image.shape[:2]
    x1 = max(0, bbox_xyxy[0] - pad)
    y1 = max(0, bbox_xyxy[1] - pad)
    x2 = min(w, bbox_xyxy[2] + pad)
    y2 = min(h, bbox_xyxy[3] + pad)
    return image[y1:y2, x1:x2]


# ════════════════════════════════════════════════════════════════════════════
# 3. SARVAM OCR (on cropped regions)
# ════════════════════════════════════════════════════════════════════════════

def sarvam_ocr_crop(crop: np.ndarray, region_name: str = "crop",
                    poll_interval: float = 3.0) -> str:
    """OCR a single cropped region via Sarvam DocAI.  Returns raw text."""
    from sarvamai import SarvamAI

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise EnvironmentError("SARVAM_API_KEY not set")

    client = SarvamAI(api_subscription_key=api_key)

    # Encode crop as JPEG bytes
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        raise RuntimeError(f"Failed to encode crop '{region_name}' as JPEG")
    img_bytes = buf.tobytes()

    print(f"  [OCR] Submitting {region_name} ({crop.shape[1]}×{crop.shape[0]} px) …")
    job_resp = client.doc_ai.parse(
        file=[(f"{region_name}.jpg", img_bytes, "image/jpeg")],
        language="hi",
        content_type="printed",
    )
    job_id = job_resp.job_id

    # Poll
    TERMINAL = {"completed", "partially_completed", "failed", "rejected"}
    while True:
        status_resp = client.doc_ai.get_status(job_id)
        if status_resp.status in TERMINAL:
            break
        time.sleep(poll_interval)

    if status_resp.status in {"failed", "rejected"}:
        print(f"  [OCR] ⚠ Job {job_id} {status_resp.status} for {region_name}")
        return ""

    # Download result ZIP
    dl_resp = client.doc_ai.get_download_url(job_id)
    http_resp = httpx.request(
        dl_resp.method.upper(), dl_resp.url,
        headers=dict(dl_resp.headers) if dl_resp.headers else {},
        follow_redirects=True,
    )
    http_resp.raise_for_status()

    # Extract text from JSON inside ZIP
    text_parts: list[str] = []
    with zipfile.ZipFile(BytesIO(http_resp.content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".json"):
                import json as _json
                data = _json.loads(zf.read(name))
                text_parts.extend(_extract_text_from_ocr(data))

    text = "\n".join(text_parts).strip()
    print(f"  [OCR] {region_name}: {len(text)} chars extracted")
    return text


def _extract_text_from_ocr(data: dict) -> list[str]:
    """Pull all text strings from Sarvam OCR JSON (handles multiple schemas)."""
    texts: list[str] = []
    # Flat blocks
    for block in data.get("blocks", []):
        t = block.get("text") or block.get("content") or ""
        if t.strip():
            texts.append(t.strip())
    # Nested pages
    for page in data.get("pages") or data.get("results") or []:
        if isinstance(page, dict):
            for block in page.get("blocks") or page.get("elements") or []:
                t = block.get("text") or block.get("content") or ""
                if t.strip():
                    texts.append(t.strip())
    return texts


# ════════════════════════════════════════════════════════════════════════════
# 4. TRANSLITERATION & LEMMATIZATION
# ════════════════════════════════════════════════════════════════════════════

def devanagari_to_iast(text: str) -> str:
    """Transliterate Devanagari text to IAST."""
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    return transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


def _split_iast_chunks(text: str, max_chars: int = 200) -> list[str]:
    """Normalize line-wrap hyphens and split IAST text into sentence/line chunks.

    ByT5-Sanskrit (chronbmm/sanskrit5-multitask) is trained on sentence-length
    inputs; feeding an entire multi-line commentary block at once causes it to
    drop lines or hit token limits.
    """
    # Rejoin words split by a printed hyphen at line end (e.g. 'ityā-\ntā' -> 'ityātā')
    cleaned = re.sub(r"-\s*\n\s*", "", text)
    # Remove editorial hyphens within compounds and leading verse numbers (e.g. '7-sad-ratna' -> 'sadratna')
    cleaned = re.sub(r"(?m)^\s*\d+[-–—.\s]+", "", cleaned)
    cleaned = cleaned.replace("-", "")
    # Split on verse/sentence delimiters (||, |, .) or newlines
    raw_segments = re.split(r"(?:\|\||\|(?=\s|$)|\n)+", cleaned)

    chunks: list[str] = []
    for seg in raw_segments:
        seg = re.sub(r"\s+", " ", seg).strip()
        if not seg:
            continue
        if len(seg) <= max_chars:
            chunks.append(seg)
        else:
            # Word-wrap oversized segments without breaking words
            words = seg.split(" ")
            buf: list[str] = []
            buf_len = 0
            for w in words:
                if buf and buf_len + 1 + len(w) > max_chars:
                    chunks.append(" ".join(buf))
                    buf = [w]
                    buf_len = len(w)
                else:
                    buf.append(w)
                    buf_len += (1 if buf_len else 0) + len(w)
            if buf:
                chunks.append(" ".join(buf))
    return chunks


def batch_byt5_lemmatize(texts: list[str], max_new_tokens: int = 512) -> list[str]:
    """Lemmatize a list of IAST strings with ByT5.  Returns full lemma for each."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if not texts:
        return []

    model_name = "chronbmm/sanskrit5-multitask"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[NLP] Loading ByT5 '{model_name}' on {device.upper()} …")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    print(f"[NLP] Model ready.  Processing {len(texts)} region(s) …")

    lemmas: list[str] = []
    for i, text in enumerate(texts):
        chunks = _split_iast_chunks(text)
        chunk_lemmas: list[str] = []
        for chunk in chunks:
            prompt = f"{BYT5_LEMMA_PREFIX} {chunk}"
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            # ByT5 is byte-level: scale max_new_tokens with input byte length
            dyn_max_tokens = max(max_new_tokens, int(inputs["input_ids"].shape[1] * 2.5) + 64)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=dyn_max_tokens,
                    num_beams=4,
                    early_stopping=True,
                )
            decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            if decoded:
                chunk_lemmas.append(decoded)

        full_lemma = " ".join(chunk_lemmas)
        lemmas.append(full_lemma)
        print(f"  [{i+1}/{len(texts)}] {len(chunks)} chunk(s)  →  {len(full_lemma)} chars")

    return lemmas


# ════════════════════════════════════════════════════════════════════════════
# 5. BRIDGE PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def run_bridge(
    image_path: Path,
    weights: Path = DEFAULT_WEIGHTS,
    output_dir: Path = OUTPUT_DIR,
    imgsz: int = 1024,
    conf: float = 0.25,
) -> Path:
    """Full pipeline: detect → crop → OCR → IAST → lemma → JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    print(f"\n{'═'*70}")
    print(f"PIPELINE BRIDGE — {image_path.name}")
    print(f"{'═'*70}")

    # ── Step 1: Layout detection ─────────────────────────────────────────────
    all_dets = detect_layout(image_path, weights, imgsz=imgsz, conf=conf)

    # ── Step 2: Filter & sort mula + tika ────────────────────────────────────
    mula_dets = sort_reading_order(filter_classes(all_dets, {"mula"}))
    tika_dets = sort_reading_order(filter_classes(all_dets, {"tika"}))

    print(f"\n[BRIDGE] mula regions: {len(mula_dets)},  tika regions: {len(tika_dets)}")

    # ── Step 3: Crop & OCR each region ───────────────────────────────────────
    print("\n[BRIDGE] ── OCR: mula regions ──")
    mula_entries = []
    for i, det in enumerate(mula_dets):
        crop = crop_region(image, det["bbox_xyxy"])
        raw_text = sarvam_ocr_crop(crop, region_name=f"mula_{i}")
        mula_entries.append({
            "region_id": i,
            "bbox_xyxy": det["bbox_xyxy"],
            "conf": det["conf"],
            "devanagari": raw_text,
        })

    print("\n[BRIDGE] ── OCR: tika regions ──")
    tika_entries = []
    for i, det in enumerate(tika_dets):
        crop = crop_region(image, det["bbox_xyxy"])
        raw_text = sarvam_ocr_crop(crop, region_name=f"tika_{i}")
        tika_entries.append({
            "region_id": i,
            "bbox_xyxy": det["bbox_xyxy"],
            "conf": det["conf"],
            "devanagari": raw_text,
        })

    # ── Step 4: Transliterate Devanagari → IAST ─────────────────────────────
    print("\n[BRIDGE] ── Transliterating to IAST ──")
    for entry in mula_entries + tika_entries:
        entry["iast"] = devanagari_to_iast(entry["devanagari"])

    # ── Step 5: Batch lemmatize ──────────────────────────────────────────────
    print("\n[BRIDGE] ── ByT5 Lemmatization: mula ──")
    mula_iast_texts = [e["iast"] for e in mula_entries if e["iast"].strip()]
    mula_lemmas = batch_byt5_lemmatize(mula_iast_texts) if mula_iast_texts else []

    print("\n[BRIDGE] ── ByT5 Lemmatization: tika ──")
    tika_iast_texts = [e["iast"] for e in tika_entries if e["iast"].strip()]
    tika_lemmas = batch_byt5_lemmatize(tika_iast_texts) if tika_iast_texts else []

    # Attach lemmas back to entries
    lemma_idx = 0
    for entry in mula_entries:
        if entry["iast"].strip():
            entry["lemma"] = mula_lemmas[lemma_idx] if lemma_idx < len(mula_lemmas) else ""
            lemma_idx += 1
        else:
            entry["lemma"] = ""

    lemma_idx = 0
    for entry in tika_entries:
        if entry["iast"].strip():
            entry["lemma"] = tika_lemmas[lemma_idx] if lemma_idx < len(tika_lemmas) else ""
            lemma_idx += 1
        else:
            entry["lemma"] = ""

    # ── Step 6: Save output JSON ─────────────────────────────────────────────
    output_data = {
        "source_image": image_path.name,
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "layout_weights": str(weights),
        "all_detections": all_dets,
        "mula_lemmas": [
            {
                "region_id": e["region_id"],
                "bbox_xyxy": e["bbox_xyxy"],
                "conf": e["conf"],
                "devanagari": e["devanagari"],
                "iast": e["iast"],
                "lemma": e["lemma"],
            }
            for e in mula_entries
        ],
        "tika_lemmas": [
            {
                "region_id": e["region_id"],
                "bbox_xyxy": e["bbox_xyxy"],
                "conf": e["conf"],
                "devanagari": e["devanagari"],
                "iast": e["iast"],
                "lemma": e["lemma"],
            }
            for e in tika_entries
        ],
    }

    stem = image_path.stem
    out_path = output_dir / f"{stem}_bridge_output.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n{'═'*70}")
    print(f"[BRIDGE] Output saved → {out_path}")
    print(f"  mula regions : {len(mula_entries)}")
    print(f"  tika regions : {len(tika_entries)}")
    print(f"  Ready for Phase 5 (pratīka sequence alignment)")
    print(f"{'═'*70}\n")

    return out_path


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end bridge: Layout Detection → OCR → IAST → Lemmatization")
    parser.add_argument("--image", "-i", type=Path, required=True,
                        help="Path to the page image to process.")
    parser.add_argument("--weights", "-w", type=Path, default=DEFAULT_WEIGHTS,
                        help="Path to trained YOLO best.pt weights.")
    parser.add_argument("--output-dir", "-o", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    run_bridge(
        image_path=args.image,
        weights=args.weights,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        conf=args.conf,
    )


if __name__ == "__main__":
    main()
