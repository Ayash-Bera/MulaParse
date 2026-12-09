"""
Master Pipeline Runner & Metrics Dashboard
===========================================
Executes the end-to-end Sanskrit commentary parsing pipeline across all phases
and prints a consolidated metrics report (IAA, mAP, CER/WER, Pratīka P/R/F1/MRR,
and stage latencies).

Pipeline Stages:
  1. Annotation & IAA Audit   (Dataset balance, IoU check, optional Cohen's κ / Krippendorff's α)
  2. CV Layout Segmentation   (Optional --train, YOLO validation mAP@0.5 & mAP@0.5:0.95)
  3. OCR + IAST + ByT5        (Layout crop → Sarvam Vision → IAST → ByT5 lemmas + optional CER/WER)
  4. Pratīka Alignment        (Smith-Waterman local lemma alignment → *_linked.json)
  5. Link Eval & HTML Viewer  (Precision, Recall, F1, MRR + outputs/linked_preview.html)

Usage:
    # Full live run on a page (uses Sarvam API + GPU ByT5):
    python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg

    # Fast offline run reusing cached bridge JSON (no API call):
    python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg --use-cached-bridge

    # With ground-truth files for IAA, CER/WER, and Pratīka P/R/F1/MRR:
    python src/run_pipeline.py --image data/raw_images/bhatti_001.jpg \
        --annotator-a data/annotations/ann1.json --annotator-b data/annotations/ann2.json \
        --gt-ocr data/annotations/bhatti_001_ocr_gt.txt \
        --gt-links data/annotations/bhatti_001_gt.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# ── Project root on sys.path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    audit_yolo_dataset,
    compute_alignment_stats,
    compute_iaa,
    evaluate_cv_map,
    evaluate_ocr_metrics,
    read_training_history_summary,
)

# ── Default paths ─────────────────────────────────────────────────────────────
DEFAULT_IMAGE     = PROJECT_ROOT / "data" / "raw_images" / "bhatti_001.jpg"
DEFAULT_DATA_YAML = PROJECT_ROOT / "data" / "yolo_dataset" / "data.yaml"
DEFAULT_WEIGHTS   = PROJECT_ROOT / "outputs" / "cv_runs" / "sanskrit_layout" / "weights" / "best.pt"
BRIDGE_DIR        = PROJECT_ROOT / "outputs" / "bridge"
LINKED_DIR        = PROJECT_ROOT / "data" / "linked_outputs"
ANNOTATIONS_DIR   = PROJECT_ROOT / "data" / "annotations"
PREVIEW_HTML      = PROJECT_ROOT / "outputs" / "linked_preview.html"
REPORT_JSON       = PROJECT_ROOT / "outputs" / "pipeline_report.json"


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _resolve_weights(weights: Path) -> Path:
    """Use requested weights, or latest sanskrit_layout* best.pt if default missing."""
    if weights.exists():
        return weights
    cv_runs = PROJECT_ROOT / "outputs" / "cv_runs"
    candidates = sorted(cv_runs.glob("sanskrit_layout*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if candidates:
        return candidates[-1]
    return weights


def _auto_find_gt_ocr(page_id: str) -> Path | None:
    """Search data/annotations/ for an OCR ground-truth file matching *page_id*."""
    for name in (
        f"{page_id}_ocr_gt.json",
        f"{page_id}_ocr_gt.txt",
        f"{page_id}_gt_ocr.txt",
    ):
        p = ANNOTATIONS_DIR / name
        if p.exists():
            return p
    return None


def _auto_find_iaa_pair() -> tuple[Path | None, Path | None]:
    """Auto-detect two annotator files in data/annotations/ if named conventionally."""
    if not ANNOTATIONS_DIR.exists():
        return None, None
    pairs = [
        ("annotator_1.json", "annotator_2.json"),
        ("annotator_a.json", "annotator_b.json"),
        ("ann1.json", "ann2.json"),
    ]
    for a, b in pairs:
        pa, pb = ANNOTATIONS_DIR / a, ANNOTATIONS_DIR / b
        if pa.exists() and pb.exists():
            return pa, pb
    return None, None


def _fmt_metric(val: float | None, as_pct: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%" if as_pct else f"{val:.4f}"


# ════════════════════════════════════════════════════════════════════════════
# Consolidated Dashboard Printer
# ════════════════════════════════════════════════════════════════════════════

def print_dashboard(report: dict[str, Any]) -> None:
    """Print a clean consolidated metrics summary across all 5 phases."""
    page_id = report["page_id"]
    iaa     = report["phases"]["iaa"]
    audit   = report["phases"]["dataset_audit"]
    cv      = report["phases"]["cv_layout"]
    cv_hist = report["phases"].get("cv_train_history")
    ocr     = report["phases"]["ocr"]
    align   = report["phases"]["alignment_stats"]
    link_ev = report["phases"]["linking_eval"]
    timing  = report["timings_sec"]

    bar = "═" * 74
    sub = "─" * 74
    print(f"\n{bar}")
    print(f"  MASTER PIPELINE METRICS REPORT  —  Page: {page_id}")
    print(bar)

    # 1. Annotation & IAA
    print("\n[1] ANNOTATION & INTER-ANNOTATOR AGREEMENT (IAA)")
    print(sub)
    if audit.get("available"):
        splits_str = ", ".join(f"{k}={v}" for k, v in audit["splits"].items())
        print(f"  Dataset Splits          : {splits_str}  (total {audit['total_images']} imgs, {audit['total_boxes']} boxes)")
        print(f"  Class Distribution      : {audit['class_distribution']}")
        print(f"  Integrity Check         : invalid={audit['invalid_boxes']} | mula↔tika IoU>0.15 conflicts={audit['mula_tika_iou_conflicts']}")
    else:
        print(f"  Dataset Audit           : {audit.get('reason')}")

    if iaa.get("available"):
        print(f"  Cohen's Kappa (κ)       : {_fmt_metric(iaa['cohens_kappa'])}")
        print(f"  Krippendorff's Alpha(α) : {_fmt_metric(iaa['krippendorffs_alpha'])}")
        print(f"  Mean Matched Box IoU    : {_fmt_metric(iaa['mean_matched_iou'])}")
        print(f"  Box Match F1 (IoU≥0.5)  : {_fmt_metric(iaa['box_f1'])}  ({iaa['matched_boxes']} matched boxes)")
    else:
        print("  IAA (κ / α / Mean IoU)  : N/A (single-annotator dataset; pass --annotator-a & --annotator-b)")

    # 2. CV Layout Segmentation (mAP)
    print("\n[2] CV LAYOUT SEGMENTATION (DocLayout-YOLO / YOLOv8)")
    print(sub)
    if cv.get("available"):
        print(f"  Eval Split              : {cv['split']}  (weights: {Path(cv['weights']).name})")
        print(f"  Precision / Recall / F1 : {_fmt_metric(cv['precision'])} / {_fmt_metric(cv['recall'])} / {_fmt_metric(cv['f1'])}")
        print(f"  mAP@0.5                 : {_fmt_metric(cv['mAP50'])}")
        print(f"  mAP@0.5:0.95            : {_fmt_metric(cv['mAP50_95'])}")
        if cv.get("per_class_ap50"):
            cls_str = "  |  ".join(f"{k}={v:.4f}" for k, v in cv["per_class_ap50"].items())
            print(f"  Per-Class AP@0.5        : {cls_str}")
    else:
        print(f"  CV Eval                 : {cv.get('reason', 'skipped')}")
    if cv_hist:
        print(f"  Best Train Epoch ({cv_hist['best_epoch']:>3d})  : val mAP@0.5={cv_hist['val_mAP50']:.4f}  mAP@0.5:0.95={cv_hist['val_mAP50_95']:.4f}")

    # 3. OCR & ByT5 Lemmatization (CER / WER)
    print("\n[3] OCR EXTRACTION & LEMMATIZATION (Sarvam Vision + ByT5)")
    print(sub)
    print(f"  Regions OCR'd           : {ocr['regions_non_empty']}/{ocr['regions_ocr_attempted']} non-empty ({_fmt_metric(ocr['non_empty_rate'], as_pct=True)})")
    print(f"  Extracted Text Volume   : Devanagari={ocr['total_devanagari_chars']} chars | IAST={ocr['total_iast_chars']} chars | Lemma={ocr['total_lemma_chars']} chars")
    if ocr.get("cer") is not None:
        print(f"  CER (Char Error Rate)   : {_fmt_metric(ocr['cer'], as_pct=True)}  (edits={ocr['cer_details']['char_edits']}/{ocr['cer_details']['ref_chars']})")
        print(f"  WER (Word Error Rate)   : {_fmt_metric(ocr['wer'], as_pct=True)}  (edits={ocr['wer_details']['word_edits']}/{ocr['wer_details']['ref_words']})")
    else:
        print("  CER / WER               : N/A (no OCR ground truth found; pass --gt-ocr <file>)")

    # 4. Pratīka Alignment & Linking Evaluation
    print("\n[4] PRATĪKA SEQUENCE ALIGNMENT & LINKING (Smith-Waterman)")
    print(sub)
    print(f"  Regions Aligned         : mūla={align['mula_regions']}  ṭīkā={align['tika_regions']}")
    print(f"  Linked Catchword Spans  : {align['total_links']}  (tokens={align['total_lemma_tokens']}, filtered meta-markers={align['filtered_meta_markers']})")
    print(f"  Mean Link Confidence    : {_fmt_metric(align['mean_confidence'])}  (min={align['min_confidence']:.4f}, max={align['max_confidence']:.4f})")
    print(f"  Mean Levenshtein Sim    : {_fmt_metric(align['mean_token_similarity'])}  |  Mean SW Score={align['mean_alignment_score']:.2f}")
    if link_ev and link_ev.get("precision") is not None:
        print(f"  Linking P / R / F1      : {_fmt_metric(link_ev['precision'])} / {_fmt_metric(link_ev['recall'])} / {_fmt_metric(link_ev['f1'])}")
        print(f"  Mean Reciprocal Rank    : {_fmt_metric(link_ev['mrr'])}  (TP={link_ev['tp']} FP={link_ev['fp']} FN={link_ev['fn']})")
    else:
        print("  Linking P / R / F1 /MRR : N/A (no pratīka GT found; pass --gt-links <file>)")

    # 5. Runtime & Artifacts
    print("\n[5] EXECUTION SUMMARY & ARTIFACTS")
    print(sub)
    t_str = "  |  ".join(f"{k}={v:.2f}s" for k, v in timing.items())
    print(f"  Timings                 : {t_str}")
    for label, path in report["artifacts"].items():
        print(f"  {label:23s} : {path}")
    print(f"{bar}\n")


# ════════════════════════════════════════════════════════════════════════════
# Master Orchestrator
# ════════════════════════════════════════════════════════════════════════════

def run_master_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Run all selected pipeline stages and return the structured metrics report."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    image_path = args.image.resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Target image not found: {image_path}")
    page_id = image_path.stem
    data_yaml = args.data_yaml.resolve()
    weights = _resolve_weights(args.weights.resolve())

    # ── Stage 0 (optional): Dataset Preparation ──────────────────────────────
    if args.prepare_dataset:
        t0 = time.perf_counter()
        from src.cv_segmentation.prepare_dataset import prepare_dataset
        print("\n[STAGE 0] Preparing YOLO dataset …")
        data_yaml = prepare_dataset()
        timings["prepare_dataset"] = round(time.perf_counter() - t0, 3)

    # ── Stage 1: Annotation Audit & IAA ──────────────────────────────────────
    t0 = time.perf_counter()
    print("\n[STAGE 1] Auditing dataset & computing IAA …")
    audit_res = audit_yolo_dataset(data_yaml)
    ann_a, ann_b = args.annotator_a, args.annotator_b
    if ann_a is None or ann_b is None:
        auto_a, auto_b = _auto_find_iaa_pair()
        ann_a = ann_a or auto_a
        ann_b = ann_b or auto_b
    iaa_res = compute_iaa(ann_a, ann_b)
    timings["iaa_audit"] = round(time.perf_counter() - t0, 3)

    # ── Stage 2 (optional): CV Training ──────────────────────────────────────
    if args.train:
        t0 = time.perf_counter()
        from src.cv_segmentation.train_layout import train as train_layout_model
        print("\n[STAGE 2a] Training layout segmentation model …")
        weights = train_layout_model(
            data_yaml=data_yaml,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
        )
        timings["cv_train"] = round(time.perf_counter() - t0, 3)

    # ── Stage 2b: CV Layout mAP Evaluation ───────────────────────────────────
    t0 = time.perf_counter()
    if args.skip_cv_eval:
        cv_res = {"available": False, "reason": "skipped via --skip-cv-eval"}
    else:
        print(f"\n[STAGE 2] Evaluating CV layout mAP on '{args.eval_split}' split …")
        cv_res = evaluate_cv_map(weights, data_yaml, split=args.eval_split, imgsz=args.imgsz)
    cv_hist = read_training_history_summary(weights)
    timings["cv_eval"] = round(time.perf_counter() - t0, 3)

    # ── Stage 3: Layout Inference + Sarvam OCR + ByT5 Lemmatization ──────────
    t0 = time.perf_counter()
    cached_bridge = BRIDGE_DIR / f"{page_id}_bridge_output.json"
    if args.use_cached_bridge and cached_bridge.exists():
        print(f"\n[STAGE 3] Reusing cached bridge output → {cached_bridge}")
        bridge_path = cached_bridge
    else:
        from src.pipeline_bridge import run_bridge
        print(f"\n[STAGE 3] Running layout detection + Sarvam OCR + ByT5 on {image_path.name} …")
        bridge_path = run_bridge(
            image_path=image_path,
            weights=weights,
            output_dir=BRIDGE_DIR,
            imgsz=args.imgsz,
            conf=args.conf,
        )
    bridge_data = json.loads(bridge_path.read_text(encoding="utf-8"))
    gt_ocr = args.gt_ocr or _auto_find_gt_ocr(page_id)
    ocr_res = evaluate_ocr_metrics(bridge_data, gt_ocr_path=gt_ocr)
    timings["ocr_nlp_bridge"] = round(time.perf_counter() - t0, 3)

    # ── Stage 4: Pratīka Sequence Alignment ──────────────────────────────────
    t0 = time.perf_counter()
    from src.nlp_linking.pratika_aligner import process_file as align_bridge_file
    print("\n[STAGE 4] Running Smith-Waterman pratīka alignment …")
    linked_path = align_bridge_file(
        bridge_path,
        output_dir=LINKED_DIR,
        sim_threshold=args.sim_threshold,
        gap_penalty=args.gap_penalty,
        window_size=args.window_size,
    )
    linked_data = json.loads(linked_path.read_text(encoding="utf-8"))
    align_stats = compute_alignment_stats(linked_data)
    timings["pratika_align"] = round(time.perf_counter() - t0, 3)

    # ── Stage 5: Link Evaluation & HTML Preview ──────────────────────────────
    t0 = time.perf_counter()
    from src.nlp_linking.evaluate_links import evaluate as evaluate_linked_pages
    print("\n[STAGE 5] Evaluating links & generating HTML viewer …")
    pred_paths = sorted(LINKED_DIR.glob("*_linked.json")) if args.eval_all_linked else [linked_path]
    link_eval_res = evaluate_linked_pages(
        pred_paths,
        gt_path=args.gt_links,
        gt_dir=ANNOTATIONS_DIR,
        html_out=PREVIEW_HTML,
    )
    timings["link_eval_html"] = round(time.perf_counter() - t0, 3)
    timings["total"] = round(time.perf_counter() - t_start, 3)

    # ── Stage 6: Persist Master Report ───────────────────────────────────────
    report: dict[str, Any] = {
        "page_id": page_id,
        "source_image": str(image_path),
        "phases": {
            "dataset_audit": audit_res,
            "iaa": iaa_res,
            "cv_layout": cv_res,
            "cv_train_history": cv_hist,
            "ocr": ocr_res,
            "alignment_stats": align_stats,
            "linking_eval": link_eval_res,
        },
        "timings_sec": timings,
        "artifacts": {
            "bridge_json": str(bridge_path),
            "linked_json": str(linked_path),
            "html_viewer": str(PREVIEW_HTML),
            "report_json": str(REPORT_JSON),
        },
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print_dashboard(report)
    return report


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Master Pipeline Runner: CV Layout → OCR → ByT5 → Pratīka Linking + Metrics"
    )
    p.add_argument("--image", "-i", type=Path, default=DEFAULT_IMAGE,
                   help="Page image to run through the pipeline.")
    p.add_argument("--weights", "-w", type=Path, default=DEFAULT_WEIGHTS,
                   help="Trained YOLO best.pt weights path.")
    p.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML,
                   help="YOLO data.yaml path for dataset audit and CV mAP eval.")
    p.add_argument("--eval-split", default="test", choices=["train", "val", "test"],
                   help="Dataset split for CV mAP evaluation.")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)

    # Stage toggles
    p.add_argument("--prepare-dataset", action="store_true",
                   help="Re-run dataset splitter before training/eval.")
    p.add_argument("--train", action="store_true",
                   help="Fine-tune YOLO layout model before inference.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--skip-cv-eval", action="store_true",
                   help="Skip running YOLO model.val() for mAP metrics.")
    p.add_argument("--use-cached-bridge", action="store_true",
                   help="Reuse outputs/bridge/<page>_bridge_output.json if present (skip Sarvam/ByT5).")
    p.add_argument("--eval-all-linked", action="store_true",
                   help="Include all *_linked.json files in outputs/linked_preview.html.")

    # Alignment params
    p.add_argument("--sim-threshold", type=float, default=0.82)
    p.add_argument("--gap-penalty", type=float, default=-1.0)
    p.add_argument("--window-size", type=int, default=2)

    # Optional ground-truth inputs for IAA / CER / P-R-F1-MRR
    p.add_argument("--annotator-a", type=Path, default=None,
                   help="Annotator A JSON (COCO or Label Studio) for IAA.")
    p.add_argument("--annotator-b", type=Path, default=None,
                   help="Annotator B JSON (COCO or Label Studio) for IAA.")
    p.add_argument("--gt-ocr", type=Path, default=None,
                   help="Ground-truth Devanagari OCR text (.txt or .json) for CER/WER.")
    p.add_argument("--gt-links", type=Path, default=None,
                   help="Ground-truth pratīka links JSON for P/R/F1/MRR.")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_master_pipeline(args)


if __name__ == "__main__":
    main()
