"""
Unified Pipeline Metrics Module
===============================
Computes all evaluation and quality metrics across the Sanskrit commentary
parsing pipeline:

  - Phase 1/2 (Annotation & IAA):
      * Dataset audit (split sizes, per-class counts, mula<->tika IoU conflicts)
      * Inter-Annotator Agreement (Mean IoU, Box F1, Cohen's kappa, Krippendorff's alpha)
  - Phase 3 (OCR Quality):
      * Character Error Rate (CER) & Word Error Rate (WER) against GT text
      * OCR extraction telemetry (Devanagari/IAST/Lemma volume, non-empty rate)
  - Phase 4 (CV Layout Segmentation):
      * Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, and per-class AP@0.5
  - Phase 5 (Pratīka Linking):
      * Linking telemetry (linked spans, mean confidence, mean Levenshtein sim)
      * Precision, Recall, F1, MRR (delegating to evaluate_links.py)
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# ════════════════════════════════════════════════════════════════════════════
# Generic Edit Distance / CER / WER
# ════════════════════════════════════════════════════════════════════════════

def _edit_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Levenshtein edit distance over sequences (chars or word tokens)."""
    if seq_a == seq_b:
        return 0
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        seq_a, seq_b = seq_b, seq_a
        la, lb = lb, la

    prev = list(range(lb + 1))
    for i, ca in enumerate(seq_a, 1):
        curr = [i]
        for j, cb in enumerate(seq_b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _normalize_ocr_text(text: str) -> str:
    """Unicode NFC normalize and collapse whitespace for fair CER/WER."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_cer(hypothesis: str, reference: str) -> dict[str, float | int]:
    """Compute Character Error Rate: edit_distance(hyp, ref) / len(ref)."""
    hyp = _normalize_ocr_text(hypothesis)
    ref = _normalize_ocr_text(reference)
    edits = _edit_distance(hyp, ref)
    ref_len = len(ref)
    cer = (edits / ref_len) if ref_len > 0 else (0.0 if len(hyp) == 0 else 1.0)
    return {"cer": round(cer, 4), "char_edits": edits, "ref_chars": ref_len, "hyp_chars": len(hyp)}


def compute_wer(hypothesis: str, reference: str) -> dict[str, float | int]:
    """Compute Word Error Rate: edit_distance(hyp_words, ref_words) / len(ref_words)."""
    hyp_w = _normalize_ocr_text(hypothesis).split()
    ref_w = _normalize_ocr_text(reference).split()
    edits = _edit_distance(hyp_w, ref_w)
    ref_len = len(ref_w)
    wer = (edits / ref_len) if ref_len > 0 else (0.0 if len(hyp_w) == 0 else 1.0)
    return {"wer": round(wer, 4), "word_edits": edits, "ref_words": ref_len, "hyp_words": len(hyp_w)}


def _extract_gt_ocr_text(gt_path: Path, field: str = "devanagari") -> dict[str, Any]:
    """Load OCR ground truth from .txt or .json file.

    Supported JSON formats:
      - {"mula": "...", "tika": "..."} or {"mula": [...], "tika": [...]}
      - {"text": "..."}
      - {"blocks": [{"text": "..."}, ...]} (e.g. Sarvam page JSON)
      - {"mula_lemmas": [{"devanagari": "..."}], "tika_lemmas": [...]}
    """
    if gt_path.suffix.lower() == ".txt":
        return {"full_text": gt_path.read_text(encoding="utf-8")}

    data = json.loads(gt_path.read_text(encoding="utf-8"))
    if isinstance(data, str):
        return {"full_text": data}

    if "text" in data and isinstance(data["text"], str):
        return {"full_text": data["text"]}

    if "blocks" in data and isinstance(data["blocks"], list):
        mula_parts, tika_parts, all_parts = [], [], []
        for b in data["blocks"]:
            t = (b.get("text") or b.get("content") or "").strip()
            if not t:
                continue
            all_parts.append(t)
            tag = (b.get("layout_tag") or b.get("class") or "").lower()
            if "mula" in tag or tag == "section-title":
                mula_parts.append(t)
            elif "tika" in tag or tag == "paragraph":
                tika_parts.append(t)
        return {
            "full_text": "\n".join(all_parts),
            "mula_text": "\n".join(mula_parts) if mula_parts else None,
            "tika_text": "\n".join(tika_parts) if tika_parts else None,
        }

    mula_txt = None
    tika_txt = None
    if "mula" in data:
        mula_txt = "\n".join(data["mula"]) if isinstance(data["mula"], list) else str(data["mula"])
    elif "mula_lemmas" in data:
        mula_txt = "\n".join(r.get(field, r.get("devanagari", "")) for r in data["mula_lemmas"])

    if "tika" in data:
        tika_txt = "\n".join(data["tika"]) if isinstance(data["tika"], list) else str(data["tika"])
    elif "tika_lemmas" in data:
        tika_txt = "\n".join(r.get(field, r.get("devanagari", "")) for r in data["tika_lemmas"])

    parts = [p for p in (mula_txt, tika_txt) if p]
    return {"full_text": "\n".join(parts), "mula_text": mula_txt, "tika_text": tika_txt}


def evaluate_ocr_metrics(
    bridge_data: dict[str, Any],
    gt_ocr_path: Path | None = None,
) -> dict[str, Any]:
    """Compute OCR extraction telemetry and (if GT provided) CER & WER."""
    mula_entries = bridge_data.get("mula_lemmas", [])
    tika_entries = bridge_data.get("tika_lemmas", [])
    all_entries = mula_entries + tika_entries

    hyp_mula = "\n".join(e.get("devanagari", "") for e in mula_entries if e.get("devanagari", "").strip())
    hyp_tika = "\n".join(e.get("devanagari", "") for e in tika_entries if e.get("devanagari", "").strip())
    hyp_all  = "\n".join(e.get("devanagari", "") for e in all_entries if e.get("devanagari", "").strip())

    non_empty = sum(1 for e in all_entries if e.get("devanagari", "").strip())
    total_regions = len(all_entries)
    total_deva_chars = sum(len(e.get("devanagari", "")) for e in all_entries)
    total_iast_chars = sum(len(e.get("iast", "")) for e in all_entries)
    total_lemma_chars = sum(len(e.get("lemma", "")) for e in all_entries)

    result: dict[str, Any] = {
        "regions_ocr_attempted": total_regions,
        "regions_non_empty": non_empty,
        "non_empty_rate": round(non_empty / total_regions, 4) if total_regions else 0.0,
        "total_devanagari_chars": total_deva_chars,
        "total_iast_chars": total_iast_chars,
        "total_lemma_chars": total_lemma_chars,
        "cer": None,
        "wer": None,
        "gt_source": str(gt_ocr_path) if gt_ocr_path else None,
        "breakdown": {},
    }

    if gt_ocr_path and gt_ocr_path.exists():
        gt = _extract_gt_ocr_text(gt_ocr_path)
        ref_all = gt.get("full_text", "")
        if ref_all:
            cer_res = compute_cer(hyp_all, ref_all)
            wer_res = compute_wer(hyp_all, ref_all)
            result["cer"] = cer_res["cer"]
            result["wer"] = wer_res["wer"]
            result["cer_details"] = cer_res
            result["wer_details"] = wer_res

        if gt.get("mula_text"):
            result["breakdown"]["mula"] = {
                **compute_cer(hyp_mula, gt["mula_text"]),
                **compute_wer(hyp_mula, gt["mula_text"]),
            }
        if gt.get("tika_text"):
            result["breakdown"]["tika"] = {
                **compute_cer(hyp_tika, gt["tika_text"]),
                **compute_wer(hyp_tika, gt["tika_text"]),
            }

    return result


# ════════════════════════════════════════════════════════════════════════════
# Phase 1 & 2: Dataset Audit & Inter-Annotator Agreement (IAA)
# ════════════════════════════════════════════════════════════════════════════

def _iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = ax1 + a[2], ay1 + a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = bx1 + b[2], by1 + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def audit_yolo_dataset(data_yaml_path: Path) -> dict[str, Any]:
    """Inspect YOLO dataset split sizes, class distribution, and IoU conflicts."""
    if not data_yaml_path.exists():
        return {"available": False, "reason": f"{data_yaml_path} not found"}

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    names: list[str] = cfg.get("names", [])

    split_counts: dict[str, int] = {}
    class_counts: Counter[str] = Counter()
    total_boxes = 0
    mula_tika_conflicts = 0
    invalid_boxes = 0

    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = root / rel
        lbl_dir = root / str(rel).replace("images", "labels", 1)
        imgs = [p for p in img_dir.iterdir() if p.is_file()] if img_dir.exists() else []
        split_counts[split] = len(imgs)

        if not lbl_dir.exists():
            continue
        for lbl_file in lbl_dir.glob("*.txt"):
            boxes_in_img: list[tuple[str, list[float]]] = []
            for line in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                cname = names[cid] if 0 <= cid < len(names) else f"class_{cid}"
                class_counts[cname] += 1
                total_boxes += 1
                if w <= 0 or h <= 0 or cx < 0 or cx > 1 or cy < 0 or cy > 1:
                    invalid_boxes += 1
                boxes_in_img.append((cname, [cx - w / 2.0, cy - h / 2.0, w, h]))

            for i in range(len(boxes_in_img)):
                for j in range(i + 1, len(boxes_in_img)):
                    ca, ba = boxes_in_img[i]
                    cb, bb = boxes_in_img[j]
                    if {ca, cb} == {"mula", "tika"} and _iou_xywh(ba, bb) > 0.15:
                        mula_tika_conflicts += 1

    return {
        "available": True,
        "splits": split_counts,
        "total_images": sum(split_counts.values()),
        "total_boxes": total_boxes,
        "class_distribution": dict(sorted(class_counts.items())),
        "mula_tika_iou_conflicts": mula_tika_conflicts,
        "invalid_boxes": invalid_boxes,
    }


def _load_boxes_by_image(path: Path) -> dict[str, list[tuple[str, list[float]]]]:
    """Load {image_name: [(class_name, [x, y, w, h]), ...]} from COCO or LS JSON."""
    from src.validate_annotations import detect_format, normalise_to_coco

    raw = json.loads(path.read_text(encoding="utf-8"))
    fmt = detect_format(raw)
    coco = normalise_to_coco(raw, fmt)
    img_map = {img["id"]: img.get("file_name", f"img_{img['id']}") for img in coco.get("images", [])}

    out: dict[str, list[tuple[str, list[float]]]] = {}
    for ann in coco.get("annotations", []):
        fname = img_map.get(ann["image_id"], f"img_{ann['image_id']}")
        out.setdefault(fname, []).append((ann.get("category_name", "unknown"), ann["bbox"]))
    return out


def _cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's kappa on paired categorical labels."""
    n = len(labels_a)
    if n == 0:
        return 0.0
    categories = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    p_e = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _krippendorffs_alpha_nominal(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute nominal Krippendorff's alpha for two coders over N matched items."""
    n = len(labels_a)
    if n == 0:
        return 0.0
    # Total pairable values = 2*n; coincidence disagreement D_o vs D_e
    d_o = sum(1.0 for a, b in zip(labels_a, labels_b) if a != b) / n
    all_vals = labels_a + labels_b
    total = len(all_vals)
    counts = Counter(all_vals)
    # Expected disagreement for nominal metric
    num = sum(c * (total - c) for c in counts.values())
    den = total * (total - 1)
    d_e = (num / den) if den > 0 else 0.0
    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return 1.0 - (d_o / d_e)


def compute_iaa(
    annotator_a: Path | None,
    annotator_b: Path | None,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute Inter-Annotator Agreement between two annotation exports."""
    if not annotator_a or not annotator_b or not annotator_a.exists() or not annotator_b.exists():
        return {
            "available": False,
            "reason": "Two annotator files (--annotator-a and --annotator-b) required to compute IAA.",
            "cohens_kappa": None,
            "krippendorffs_alpha": None,
            "mean_matched_iou": None,
            "box_f1": None,
        }

    boxes_a = _load_boxes_by_image(annotator_a)
    boxes_b = _load_boxes_by_image(annotator_b)
    common_images = sorted(set(boxes_a) & set(boxes_b))

    matched_ious: list[float] = []
    matched_cls_a: list[str] = []
    matched_cls_b: list[str] = []
    total_a = sum(len(boxes_a[k]) for k in common_images)
    total_b = sum(len(boxes_b[k]) for k in common_images)

    for fname in common_images:
        list_a = boxes_a[fname]
        list_b = boxes_b[fname]
        candidates: list[tuple[float, int, int]] = []
        for i, (_, ba) in enumerate(list_a):
            for j, (_, bb) in enumerate(list_b):
                iou = _iou_xywh(ba, bb)
                if iou >= iou_threshold:
                    candidates.append((iou, i, j))
        candidates.sort(reverse=True)

        used_a, used_b = set(), set()
        for iou, i, j in candidates:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            matched_ious.append(iou)
            matched_cls_a.append(list_a[i][0])
            matched_cls_b.append(list_b[j][0])

    n_match = len(matched_ious)
    prec = n_match / total_a if total_a else 0.0
    rec = n_match / total_b if total_b else 0.0
    box_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    pct_agree = (sum(1 for a, b in zip(matched_cls_a, matched_cls_b) if a == b) / n_match) if n_match else 0.0

    return {
        "available": True,
        "shared_images": len(common_images),
        "total_boxes_a": total_a,
        "total_boxes_b": total_b,
        "matched_boxes": n_match,
        "box_f1": round(box_f1, 4),
        "mean_matched_iou": round(sum(matched_ious) / n_match, 4) if n_match else 0.0,
        "percent_class_agreement": round(pct_agree, 4),
        "cohens_kappa": round(_cohens_kappa(matched_cls_a, matched_cls_b), 4),
        "krippendorffs_alpha": round(_krippendorffs_alpha_nominal(matched_cls_a, matched_cls_b), 4),
    }


# ════════════════════════════════════════════════════════════════════════════
# Phase 4: CV Layout Segmentation Metrics (mAP, P, R, Per-Class AP)
# ════════════════════════════════════════════════════════════════════════════

def evaluate_cv_map(
    weights_path: Path,
    data_yaml_path: Path,
    split: str = "test",
    imgsz: int = 1024,
) -> dict[str, Any]:
    """Run YOLO validation on *split* and return mAP@0.5, mAP@0.5:0.95, P, R."""
    if not weights_path.exists():
        return {"available": False, "reason": f"Weights not found: {weights_path}"}
    if not data_yaml_path.exists():
        return {"available": False, "reason": f"data.yaml not found: {data_yaml_path}"}

    from ultralytics import YOLO

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    class_names = cfg.get("names", [])

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml_path),
        split=split,
        imgsz=imgsz,
        batch=1,
        verbose=False,
    )

    prec = float(metrics.box.mp) if hasattr(metrics.box, "mp") else 0.0
    rec = float(metrics.box.mr) if hasattr(metrics.box, "mr") else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    per_class_ap50: dict[str, float] = {}
    if hasattr(metrics.box, "ap_class_index") and hasattr(metrics.box, "ap50"):
        for idx, ap in enumerate(metrics.box.ap50):
            if idx < len(metrics.box.ap_class_index):
                cid = int(metrics.box.ap_class_index[idx])
                cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"
            else:
                cname = f"class_{idx}"
            per_class_ap50[cname] = round(float(ap), 4)

    return {
        "available": True,
        "weights": str(weights_path),
        "split": split,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map5095, 4),
        "per_class_ap50": per_class_ap50,
    }


def read_training_history_summary(weights_path: Path) -> dict[str, Any] | None:
    """Read best validation epoch metrics from sibling results.csv if present."""
    csv_path = weights_path.parent.parent / "results.csv"
    if not csv_path.exists():
        return None
    best_row: dict[str, str] | None = None
    best_map = -1.0
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_clean = {k.strip(): v.strip() for k, v in row.items() if k}
            try:
                m = float(row_clean.get("metrics/mAP50(B)", -1.0))
            except ValueError:
                continue
            if m >= best_map:
                best_map = m
                best_row = row_clean
    if not best_row:
        return None
    return {
        "best_epoch": int(float(best_row.get("epoch", 0))),
        "val_precision": round(float(best_row.get("metrics/precision(B)", 0.0)), 4),
        "val_recall": round(float(best_row.get("metrics/recall(B)", 0.0)), 4),
        "val_mAP50": round(float(best_row.get("metrics/mAP50(B)", 0.0)), 4),
        "val_mAP50_95": round(float(best_row.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


# ════════════════════════════════════════════════════════════════════════════
# Phase 5: Alignment Telemetry
# ════════════════════════════════════════════════════════════════════════════

def compute_alignment_stats(linked_data: dict[str, Any]) -> dict[str, Any]:
    """Summarize pratīka alignment outputs for a linked page JSON."""
    mula_regs = linked_data.get("mula_regions", [])
    tika_regs = linked_data.get("tika_regions", [])
    links = linked_data.get("links", [])

    total_tokens = sum(len(r.get("tokens", [])) for r in mula_regs + tika_regs)
    meta_tokens = sum(
        1 for r in mula_regs + tika_regs for t in r.get("tokens", []) if t.get("is_meta_marker")
    )
    confs = [lk.get("confidence", 0.0) for lk in links]
    sims = [lk.get("avg_token_similarity", 0.0) for lk in links]
    scores = [lk.get("alignment_score", 0.0) for lk in links]

    return {
        "mula_regions": len(mula_regs),
        "tika_regions": len(tika_regs),
        "total_links": len(links),
        "total_lemma_tokens": total_tokens,
        "filtered_meta_markers": meta_tokens,
        "mean_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        "min_confidence": round(min(confs), 4) if confs else 0.0,
        "max_confidence": round(max(confs), 4) if confs else 0.0,
        "mean_token_similarity": round(sum(sims) / len(sims), 4) if sims else 0.0,
        "mean_alignment_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
    }
