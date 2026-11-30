"""
Phase 0 Smoke Test  –  Sarvam DocAI OCR  →  ByT5-Sanskrit Lemmatization
=========================================================================
Usage:
    python src/test_pipeline.py

Env:
    SARVAM_API_KEY  –  Sarvam AI subscription key (or set in .env)

Outputs:
    data/ocr_outputs/smoke_test/   –  extracted ZIP contents (JSON + assets)
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import httpx


# ── env ──────────────────────────────────────────────────────────────────────
def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency required)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


_load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
RAW_IMAGES_DIR = PROJECT_ROOT / "data" / "raw_images"
OCR_OUT_DIR    = PROJECT_ROOT / "data" / "ocr_outputs" / "smoke_test"
OCR_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Sarvam parse task token for ByT5 lemmatization ───────────────────────────
BYT5_LEMMA_PREFIX = "L"   # task token for chronbmm/sanskrit5-multitask


# ════════════════════════════════════════════════════════════════════════════
# 1.  SARVAM DOCUMENT AI  –  OCR
# ════════════════════════════════════════════════════════════════════════════

def sarvam_ocr(image_path: Path, poll_interval: float = 3.0) -> dict:
    """Submit *image_path* to Sarvam DocAI parse, poll until done, extract ZIP.

    Returns the parsed JSON object (first JSON file inside the result ZIP).
    The full ZIP is extracted to ``OCR_OUT_DIR``.
    """
    from sarvamai import SarvamAI

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise EnvironmentError("SARVAM_API_KEY is not set in environment / .env")

    client = SarvamAI(api_subscription_key=api_key)

    # ── 1a. Submit parse job ─────────────────────────────────────────────────
    print(f"\n[OCR] Submitting '{image_path.name}' to Sarvam DocAI parse …")
    with image_path.open("rb") as fh:
        job_resp = client.doc_ai.parse(
            file=[(image_path.name, fh, "image/jpeg")],
            language="hi",          # Devanagari / Sanskrit
            content_type="printed",
        )

    job_id = job_resp.job_id
    print(f"[OCR] Job accepted  →  job_id={job_id!r}  status={job_resp.status!r}")

    # ── 1b. Poll until terminal ──────────────────────────────────────────────
    TERMINAL = {"completed", "partially_completed", "failed", "rejected"}
    while True:
        status_resp = client.doc_ai.get_status(job_id)
        status = status_resp.status
        progress = getattr(status_resp, "progress", None)
        print(f"[OCR] status={status!r}  progress={progress}")
        if status in TERMINAL:
            break
        time.sleep(poll_interval)

    if status in {"failed", "rejected"}:
        raise RuntimeError(f"Sarvam DocAI job ended with status={status!r}")

    # ── 1c. Fetch download URL and retrieve ZIP ──────────────────────────────
    print("[OCR] Fetching download URL …")
    dl_resp = client.doc_ai.get_download_url(job_id)

    method  = dl_resp.method.upper()
    url     = dl_resp.url
    headers = dict(dl_resp.headers) if dl_resp.headers else {}
    print(f"[OCR] Downloading via {method} {url[:80]}…")

    http_resp = httpx.request(method, url, headers=headers, follow_redirects=True)
    http_resp.raise_for_status()

    # ── 1d. Extract ZIP ──────────────────────────────────────────────────────
    zip_bytes = BytesIO(http_resp.content)
    with zipfile.ZipFile(zip_bytes) as zf:
        zf.extractall(OCR_OUT_DIR)
        names = zf.namelist()

    print(f"\n[OCR] Extracted {len(names)} file(s) to: {OCR_OUT_DIR}")
    for n in names:
        print(f"       • {n}")

    # ── 1e. Load & display the first JSON file ───────────────────────────────
    json_files = [OCR_OUT_DIR / n for n in names if n.lower().endswith(".json")]
    if not json_files:
        raise FileNotFoundError("No JSON file found inside the Sarvam output ZIP.")

    json_path = json_files[0]
    with json_path.open(encoding="utf-8") as f:
        ocr_data = json.load(f)

    _print_ocr_structure(ocr_data, json_path.name)
    return ocr_data


def _print_ocr_structure(ocr_data: dict, filename: str) -> None:
    """Pretty-print the top-level OCR JSON structure so we understand the schema."""
    print(f"\n{'━'*60}")
    print(f"[OCR] JSON structure of '{filename}'")
    print(f"{'━'*60}")
    print(f"Top-level keys : {list(ocr_data.keys())}")

    # Navigate into pages / blocks depending on Sarvam's schema
    pages = ocr_data.get("pages") or ocr_data.get("results") or []
    if isinstance(pages, list) and pages:
        page0 = pages[0]
        print(f"\nPages count    : {len(pages)}")
        print(f"Page[0] keys   : {list(page0.keys()) if isinstance(page0, dict) else type(page0)}")

        blocks = page0.get("blocks") or page0.get("elements") or page0.get("content") or []
        if isinstance(blocks, list) and blocks:
            print(f"Blocks count   : {len(blocks)}")
            print(f"\nFirst block sample:")
            print(json.dumps(blocks[0], indent=2, ensure_ascii=False))

    elif "blocks" in ocr_data:
        blocks = ocr_data["blocks"]
        print(f"\nBlocks count   : {len(blocks)}")
        print(f"\nFirst block sample:")
        print(json.dumps(blocks[0], indent=2, ensure_ascii=False))

    print(f"{'━'*60}\n")


# ════════════════════════════════════════════════════════════════════════════
# 2.  ByT5-SANSKRIT  –  LEMMATIZATION
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# 2a.  DEVANAGARI → IAST  TRANSLITERATION
# ════════════════════════════════════════════════════════════════════════════

def devanagari_to_iast(lines: list[str]) -> list[str]:
    """Convert a list of Devanagari strings to IAST romanisation.

    Uses ``indic_transliteration`` (already in the project venv).
    Non-Devanagari characters (punctuation, digits, spaces) pass through
    unchanged because the library handles them transparently.
    """
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate

    return [
        transliterate(line, sanscript.DEVANAGARI, sanscript.IAST)
        for line in lines
    ]


# ════════════════════════════════════════════════════════════════════════════
# 2b.  ByT5-SANSKRIT  –  LEMMATIZATION  (input must be IAST)
# ════════════════════════════════════════════════════════════════════════════

def byt5_lemmatize(lines: list[str], max_new_tokens: int = 256) -> list[str]:
    """Lemmatize *lines* (Devanagari text) with chronbmm/sanskrit5-multitask.

    Pipeline:
      1. Devanagari → IAST  (ByT5 expects romanised IAST, not raw Devanagari)
      2. Prepend ``L`` task token
      3. Generate with beam search
      4. Return decoded IAST lemma strings

    Returns a list of (iast_input, iast_lemma) tuples so callers can inspect
    the intermediate IAST form; ``print_side_by_side`` unpacks both.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # ── 2b-i. Transliterate to IAST ─────────────────────────────────────────
    iast_lines = devanagari_to_iast(lines)
    print("\n[NLP] Devanagari → IAST transliteration:")
    for orig, iast in zip(lines, iast_lines):
        print(f"  देव: {orig}")
        print(f"  IAST: {iast}\n")

    # ── 2b-ii. Load model ────────────────────────────────────────────────────
    model_name = "chronbmm/sanskrit5-multitask"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[NLP] Loading ByT5 model '{model_name}' on {device.upper()} …")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    print("[NLP] Model ready.\n")

    # ── 2b-iii. Generate lemmas ──────────────────────────────────────────────
    results: list[tuple[str, str]] = []
    for iast_line in iast_lines:
        prompt = f"{BYT5_LEMMA_PREFIX} {iast_line.strip()}"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                early_stopping=True,
            )
        decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        results.append((iast_line, decoded))

    return results


# ════════════════════════════════════════════════════════════════════════════
# 3.  HELPERS
# ════════════════════════════════════════════════════════════════════════════

def extract_devanagari_lines(ocr_data: dict, n: int = 3) -> list[str]:
    """Pull the first *n* non-empty Devanagari text lines from the OCR output.

    Handles both flat ``blocks`` and nested ``pages[*].blocks`` schemas.
    """
    import unicodedata

    def is_devanagari(text: str) -> bool:
        return any(unicodedata.name(ch, "").startswith("DEVANAGARI") for ch in text)

    def iter_text_blocks(data: dict):
        # Flat schema
        for block in data.get("blocks", []):
            yield block.get("text") or block.get("content") or ""
        # Nested pages schema
        for page in data.get("pages") or data.get("results") or []:
            if isinstance(page, dict):
                for block in page.get("blocks") or page.get("elements") or []:
                    yield block.get("text") or block.get("content") or ""

    lines: list[str] = []
    for text in iter_text_blocks(ocr_data):
        text = text.strip()
        if text and is_devanagari(text):
            lines.append(text)
        if len(lines) >= n:
            break

    if not lines:
        # Fallback: return any non-empty text block
        for text in iter_text_blocks(ocr_data):
            text = text.strip()
            if text:
                lines.append(text)
            if len(lines) >= n:
                break

    return lines


def print_side_by_side(raw_lines: list[str], lemma_pairs: list[tuple[str, str]]) -> None:
    """Print raw Devanagari OCR lines, their IAST form, and ByT5 lemmatized output."""
    print(f"\n{'═'*70}")
    print("SIDE-BY-SIDE: Raw OCR (Devanagari)  ↔  IAST  ↔  ByT5 Lemma")
    print(f"{'═'*70}")
    for i, (raw, (iast_in, iast_lemma)) in enumerate(zip(raw_lines, lemma_pairs), 1):
        print(f"\n[Line {i}]")
        print(f"  देव  (raw) : {raw}")
        print(f"  IAST (in)  : {iast_in}")
        print(f"  LEMMA(out) : {iast_lemma}")
    print(f"\n{'═'*70}\n")


# ════════════════════════════════════════════════════════════════════════════
# 4.  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # Pick the first image in data/raw_images/
    images = sorted(RAW_IMAGES_DIR.glob("*.jpg")) + sorted(RAW_IMAGES_DIR.glob("*.png"))
    if not images:
        sys.exit(f"[ERROR] No images found in {RAW_IMAGES_DIR}")

    #Choose the image number
    image_path = images[0]
    print(f"[PIPELINE] Using image: {image_path}")

    # ── Step 1: Sarvam OCR ───────────────────────────────────────────────────
    ocr_data = sarvam_ocr(image_path)

    # ── Step 2: Extract Devanagari lines ─────────────────────────────────────
    raw_lines = extract_devanagari_lines(ocr_data, n=3)
    if not raw_lines:
        sys.exit("[ERROR] No text lines extracted from OCR output.")

    print(f"[NLP] Extracted {len(raw_lines)} line(s) for lemmatization:")
    for i, l in enumerate(raw_lines, 1):
        print(f"  {i}. {l}")

    # ── Step 3: ByT5 lemmatization (Devanagari → IAST → lemma) ──────────────
    lemma_pairs = byt5_lemmatize(raw_lines)

    # ── Step 4: Report ───────────────────────────────────────────────────────
    print_side_by_side(raw_lines, lemma_pairs)
    print("[PIPELINE] Smoke test complete ✓")


if __name__ == "__main__":
    main()
