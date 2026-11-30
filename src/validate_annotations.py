"""
Annotation Validator — Phase 1 Quality Gate
============================================
Reads Label Studio / COCO JSON annotations from ``data/annotations/``,
validates bounding-box integrity, checks for high-IoU overlaps between
mula and tika, and renders preview images to ``data/annotations/preview/``.

Usage:
    python src/validate_annotations.py                              # auto-detect
    python src/validate_annotations.py --format coco                # force COCO
    python src/validate_annotations.py --format label-studio        # force LS
    python src/validate_annotations.py --input path/to/file.json    # specific file
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT    = Path(__file__).resolve().parent.parent
RAW_IMAGES_DIR  = PROJECT_ROOT / "data" / "raw_images"
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
PREVIEW_DIR     = ANNOTATIONS_DIR / "preview"

# ── Layout class definitions ─────────────────────────────────────────────────
CATEGORY_NAMES = {"mula", "tika", "header", "page_number", "footnote"}

CATEGORY_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "mula":        (0,   0,   255),   # red
    "tika":        (243, 150, 33),    # blue
    "header":      (80,  175, 76),    # green
    "page_number": (7,   193, 255),   # amber
    "footnote":    (176, 39,  156),   # purple
}

# ── Thresholds ────────────────────────────────────────────────────────────────
IOU_MULA_TIKA_THRESHOLD   = 0.15   # max allowed IoU between mula & tika
IOU_SAME_CLASS_THRESHOLD   = 0.50   # max allowed IoU between same-class boxes
MIN_BOX_AREA               = 25     # px²  — anything smaller is suspect


# ════════════════════════════════════════════════════════════════════════════
# Format Detection & Normalisation
# ════════════════════════════════════════════════════════════════════════════

def detect_format(data: Any) -> str:
    """Return ``'coco'`` or ``'label-studio'`` based on the JSON structure."""
    if isinstance(data, list):
        # Label Studio exports a JSON array of task dicts
        return "label-studio"
    if isinstance(data, dict) and "images" in data and "annotations" in data:
        return "coco"
    raise ValueError(
        "Cannot auto-detect annotation format. "
        "Expected a COCO dict (with 'images' & 'annotations') "
        "or a Label Studio list. Use --format to force."
    )


def normalise_to_coco(data: Any, fmt: str) -> dict:
    """Convert whatever format we have into a normalised COCO-style dict.

    Returns::

        {
          "images":      [{"id": int, "file_name": str, "width": int, "height": int}, ...],
          "annotations": [{"id": int, "image_id": int, "category_id": int,
                           "category_name": str, "bbox": [x,y,w,h]}, ...],
          "categories":  [{"id": int, "name": str}, ...]
        }
    """
    if fmt == "coco":
        # Build a category id → name map
        cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
        for ann in data.get("annotations", []):
            ann["category_name"] = cat_map.get(ann.get("category_id"), "unknown")
        return data

    # ── Label Studio → COCO ──────────────────────────────────────────────────
    images: list[dict] = []
    annotations: list[dict] = []
    ann_id = 0

    for task in data:
        # Each task has an image and a list of annotation results
        file_name = task.get("data", {}).get("image", "")
        # Strip Label Studio storage prefix (e.g. /data/upload/5/image.jpg)
        if "/" in file_name:
            file_name = file_name.rsplit("/", 1)[-1]

        img_id = task.get("id", len(images))

        # Try to read image dimensions from the first result
        orig_w, orig_h = None, None
        for ann_set in task.get("annotations", []):
            for result in ann_set.get("result", []):
                orig_w = result.get("original_width", orig_w)
                orig_h = result.get("original_height", orig_h)

        images.append({
            "id": img_id,
            "file_name": file_name,
            "width":  orig_w or 0,
            "height": orig_h or 0,
        })

        for ann_set in task.get("annotations", []):
            for result in ann_set.get("result", []):
                if result.get("type") != "rectanglelabels":
                    continue
                value = result.get("value", {})
                labels = value.get("rectanglelabels", [])
                if not labels:
                    continue

                # Label Studio stores bbox as percentages
                x_pct = value.get("x", 0)
                y_pct = value.get("y", 0)
                w_pct = value.get("width", 0)
                h_pct = value.get("height", 0)
                ow = result.get("original_width", orig_w or 1)
                oh = result.get("original_height", orig_h or 1)

                x = x_pct / 100.0 * ow
                y = y_pct / 100.0 * oh
                w = w_pct / 100.0 * ow
                h = h_pct / 100.0 * oh

                ann_id += 1
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_name": labels[0],
                    "category_id": _cat_name_to_id(labels[0]),
                    "bbox": [x, y, w, h],
                })

    categories = [{"id": i + 1, "name": n} for i, n in enumerate(sorted(CATEGORY_NAMES))]
    return {"images": images, "annotations": annotations, "categories": categories}


def _cat_name_to_id(name: str) -> int:
    _map = {n: i + 1 for i, n in enumerate(sorted(CATEGORY_NAMES))}
    return _map.get(name, -1)


# ════════════════════════════════════════════════════════════════════════════
# Validation Checks
# ════════════════════════════════════════════════════════════════════════════

class ValidationError:
    """Single validation issue."""

    def __init__(self, level: str, image: str, ann_id: int | None, message: str):
        self.level = level      # "ERROR" or "WARN"
        self.image = image
        self.ann_id = ann_id
        self.message = message

    def __str__(self) -> str:
        aid = f" ann={self.ann_id}" if self.ann_id is not None else ""
        return f"[{self.level}] {self.image}{aid}: {self.message}"


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """IoU between two ``[x, y, w, h]`` boxes."""
    ax1, ay1 = box_a[0], box_a[1]
    ax2, ay2 = ax1 + box_a[2], ay1 + box_a[3]
    bx1, by1 = box_b[0], box_b[1]
    bx2, by2 = bx1 + box_b[2], by1 + box_b[3]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def validate(coco: dict) -> list[ValidationError]:
    """Run all checks. Returns a list of issues (may be empty = all good)."""
    errors: list[ValidationError] = []
    img_map = {img["id"]: img for img in coco.get("images", [])}

    # Group annotations by image
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    for img_id, anns in anns_by_image.items():
        img = img_map.get(img_id, {})
        fname = img.get("file_name", f"image_{img_id}")
        iw = img.get("width", 0)
        ih = img.get("height", 0)

        for ann in anns:
            aid = ann["id"]
            cat = ann.get("category_name", "unknown")
            bbox = ann.get("bbox", [])

            # ── Check: valid bbox length ─────────────────────────────────
            if len(bbox) != 4:
                errors.append(ValidationError("ERROR", fname, aid,
                    f"bbox has {len(bbox)} values, expected 4."))
                continue

            x, y, w, h = bbox

            # ── Check: non-zero dimensions ───────────────────────────────
            if w <= 0 or h <= 0:
                errors.append(ValidationError("ERROR", fname, aid,
                    f"bbox has non-positive dimensions: w={w}, h={h}."))

            # ── Check: tiny box ──────────────────────────────────────────
            if w * h < MIN_BOX_AREA:
                errors.append(ValidationError("WARN", fname, aid,
                    f"bbox area ({w*h:.0f} px²) below threshold ({MIN_BOX_AREA})."))

            # ── Check: out-of-bounds ─────────────────────────────────────
            if iw > 0 and ih > 0:
                if x < 0 or y < 0 or (x + w) > iw + 1 or (y + h) > ih + 1:
                    errors.append(ValidationError("ERROR", fname, aid,
                        f"bbox [{x:.0f},{y:.0f},{w:.0f},{h:.0f}] "
                        f"exceeds image bounds ({iw}×{ih})."))

            # ── Check: empty label ───────────────────────────────────────
            if cat not in CATEGORY_NAMES:
                errors.append(ValidationError("ERROR", fname, aid,
                    f"unknown category '{cat}'. "
                    f"Expected one of {sorted(CATEGORY_NAMES)}."))

        # ── Check: pairwise IoU ──────────────────────────────────────────
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                a, b = anns[i], anns[j]
                iou = compute_iou(a["bbox"], b["bbox"])

                cat_a = a.get("category_name", "")
                cat_b = b.get("category_name", "")

                # Mula vs Tika overlap
                if {cat_a, cat_b} == {"mula", "tika"} and iou > IOU_MULA_TIKA_THRESHOLD:
                    errors.append(ValidationError("ERROR", fname, None,
                        f"mula (ann {a['id']}) ↔ tika (ann {b['id']}) "
                        f"IoU={iou:.3f} exceeds {IOU_MULA_TIKA_THRESHOLD}."))

                # Same-class duplicate
                elif cat_a == cat_b and iou > IOU_SAME_CLASS_THRESHOLD:
                    errors.append(ValidationError("WARN", fname, None,
                        f"possible duplicate: ann {a['id']} & {b['id']} "
                        f"(both '{cat_a}') IoU={iou:.3f}."))

                # Any cross-class overlap above mula-tika threshold
                elif cat_a != cat_b and iou > IOU_MULA_TIKA_THRESHOLD:
                    errors.append(ValidationError("WARN", fname, None,
                        f"high overlap: '{cat_a}' (ann {a['id']}) ↔ "
                        f"'{cat_b}' (ann {b['id']}) IoU={iou:.3f}."))

    return errors


# ════════════════════════════════════════════════════════════════════════════
# Preview Rendering
# ════════════════════════════════════════════════════════════════════════════

def render_previews(coco: dict, raw_dir: Path, out_dir: Path) -> list[Path]:
    """Draw annotated bounding boxes on copies of raw images.

    Saves preview images to *out_dir* and returns paths of written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    img_map = {img["id"]: img for img in coco.get("images", [])}

    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    written: list[Path] = []
    for img_id, anns in anns_by_image.items():
        img_info = img_map.get(img_id, {})
        fname = img_info.get("file_name", "")
        src_path = raw_dir / fname

        if not src_path.exists():
            print(f"  [WARN] Raw image not found: {src_path}")
            continue

        canvas = cv2.imread(str(src_path))
        if canvas is None:
            print(f"  [WARN] Could not read image: {src_path}")
            continue

        for ann in anns:
            cat = ann.get("category_name", "unknown")
            colour = CATEGORY_COLOURS_BGR.get(cat, (200, 200, 200))
            x, y, w, h = [int(round(v)) for v in ann["bbox"]]

            # Draw filled translucent rectangle
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), colour, -1)
            cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0, canvas)

            # Draw border
            cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2)

            # Label text
            label = f"{cat} #{ann['id']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x, y - th - 6), (x + tw + 4, y), colour, -1)
            cv2.putText(canvas, label, (x + 2, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)

        dst_path = out_dir / f"preview_{fname}"
        cv2.imwrite(str(dst_path), canvas)
        written.append(dst_path)
        print(f"  [PREVIEW] {dst_path}")

    return written


# ════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ════════════════════════════════════════════════════════════════════════════

def find_annotation_files(directory: Path) -> list[Path]:
    """Return all JSON files in *directory* (non-recursive)."""
    return sorted(directory.glob("*.json"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate DLA annotations and render previews.")
    parser.add_argument(
        "--input", "-i", type=Path, default=None,
        help="Path to a specific annotation JSON file. "
             "Default: auto-scan data/annotations/.")
    parser.add_argument(
        "--format", "-f", choices=["coco", "label-studio"], default=None,
        help="Force annotation format. Default: auto-detect.")
    parser.add_argument(
        "--images", type=Path, default=RAW_IMAGES_DIR,
        help="Path to raw images directory.")
    parser.add_argument(
        "--preview-dir", type=Path, default=PREVIEW_DIR,
        help="Output directory for preview images.")
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Skip rendering preview images.")
    args = parser.parse_args()

    # ── Locate annotation files ──────────────────────────────────────────────
    if args.input:
        json_files = [args.input]
    else:
        ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        json_files = find_annotation_files(ANNOTATIONS_DIR)

    if not json_files:
        print(f"[INFO] No annotation JSON files found in {ANNOTATIONS_DIR}.")
        print("       Export from Label Studio (COCO format) and save to that directory.")
        sys.exit(0)

    # ── Process each file ────────────────────────────────────────────────────
    total_errors = 0
    total_warnings = 0

    for jpath in json_files:
        print(f"\n{'━'*60}")
        print(f"Validating: {jpath}")
        print(f"{'━'*60}")

        with jpath.open(encoding="utf-8") as f:
            raw_data = json.load(f)

        fmt = args.format or detect_format(raw_data)
        print(f"  Format detected: {fmt}")

        coco = normalise_to_coco(raw_data, fmt)

        n_images = len(coco.get("images", []))
        n_anns   = len(coco.get("annotations", []))
        print(f"  Images: {n_images}   Annotations: {n_anns}")

        # ── Validate ─────────────────────────────────────────────────────────
        issues = validate(coco)

        errs  = [e for e in issues if e.level == "ERROR"]
        warns = [e for e in issues if e.level == "WARN"]
        total_errors += len(errs)
        total_warnings += len(warns)

        if not issues:
            print("  ✅ All checks passed.")
        else:
            for issue in issues:
                print(f"  {issue}")
            print(f"\n  Summary: {len(errs)} error(s), {len(warns)} warning(s).")

        # ── Render previews ──────────────────────────────────────────────────
        if not args.no_preview and n_anns > 0:
            print(f"\n  Rendering previews → {args.preview_dir}")
            render_previews(coco, args.images, args.preview_dir)

    # ── Final summary ────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"TOTAL:  {total_errors} error(s),  {total_warnings} warning(s)  "
          f"across {len(json_files)} file(s).")
    if total_errors > 0:
        print("❌  Fix all errors before proceeding to Phase 2.")
        sys.exit(1)
    else:
        print("✅  Annotations pass validation.")
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()
