"""
Phase 4 — DocLayout-YOLO Training for Sanskrit Commentary Segmentation
=======================================================================
Fine-tunes DocLayout-YOLO (or yolov8s.pt fallback) on the 5-class
Devanagari layout dataset.

Key design decisions:
  - imgsz=1024 for tight Shirolekha boundary separation
  - batch=4 to fit within 8 GB VRAM
  - fliplr=0, flipud=0 (Devanagari orientation must not be flipped)
  - Mild scale/brightness jitter kept for robustness

Usage:
    python src/cv_segmentation/train_layout.py
    python src/cv_segmentation/train_layout.py --epochs 50 --batch 2
    python src/cv_segmentation/train_layout.py --weights yolov8s.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_YAML    = PROJECT_ROOT / "data" / "yolo_dataset" / "data.yaml"
RUNS_DIR     = PROJECT_ROOT / "outputs" / "cv_runs"
EVAL_DIR     = PROJECT_ROOT / "outputs" / "cv_eval"

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_WEIGHTS = "doclayout_yolo"   # will try DocLayout-YOLO first
FALLBACK_WEIGHTS = "yolov8s.pt"
DEFAULT_EPOCHS  = 100
DEFAULT_BATCH   = 4
DEFAULT_IMGSZ   = 1024


# ════════════════════════════════════════════════════════════════════════════
# Model Loading
# ════════════════════════════════════════════════════════════════════════════

def load_model(weights: str):
    """Try DocLayout-YOLO, fall back to ultralytics YOLOv8."""
    if weights == "doclayout_yolo":
        try:
            from doclayout_yolo import YOLOv10
            print("[TRAIN] Loading DocLayout-YOLO (YOLOv10) …")
            model = YOLOv10.from_pretrained("juliozhao/DocLayout-YOLO-DocStructBench")
            print("[TRAIN] DocLayout-YOLO loaded ✓")
            return model
        except Exception as e:
            print(f"[TRAIN] DocLayout-YOLO failed ({e}), falling back to {FALLBACK_WEIGHTS}")
            weights = FALLBACK_WEIGHTS

    from ultralytics import YOLO
    print(f"[TRAIN] Loading YOLO weights: {weights}")
    model = YOLO(weights)
    print(f"[TRAIN] Loaded ✓")
    return model


# ════════════════════════════════════════════════════════════════════════════
# Training
# ════════════════════════════════════════════════════════════════════════════

def train(
    weights: str = DEFAULT_WEIGHTS,
    data_yaml: Path = DATA_YAML,
    epochs: int = DEFAULT_EPOCHS,
    batch: int = DEFAULT_BATCH,
    imgsz: int = DEFAULT_IMGSZ,
    project: Path = RUNS_DIR,
    name: str = "sanskrit_layout",
) -> Path:
    """Fine-tune the model and return the path to best.pt."""

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found at {data_yaml}. "
            "Run prepare_dataset.py first."
        )

    model = load_model(weights)

    print(f"\n[TRAIN] Starting training …")
    print(f"  data     : {data_yaml}")
    print(f"  epochs   : {epochs}")
    print(f"  batch    : {batch}")
    print(f"  imgsz    : {imgsz}")
    print(f"  project  : {project}")
    print(f"  name     : {name}")
    print(f"  fliplr=0  flipud=0  (Devanagari orientation preserved)")
    print()

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=str(project),
        name=name,

        # ── Augmentation: disable flips, keep mild jitter ────────────────
        fliplr=0.0,
        flipud=0.0,
        scale=0.3,          # mild random rescale ±30 %
        hsv_h=0.01,         # tiny hue jitter
        hsv_s=0.3,          # moderate saturation jitter
        hsv_v=0.3,          # moderate brightness jitter
        translate=0.1,      # slight translation
        mosaic=0.5,         # half-strength mosaic

        # ── Misc ─────────────────────────────────────────────────────────
        patience=20,         # early stopping patience
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )

    # ── Locate best.pt ───────────────────────────────────────────────────────
    run_dir = project / name
    # Ultralytics may append a numeric suffix if the name already exists
    if not run_dir.exists():
        candidates = sorted(project.glob(f"{name}*"), key=lambda p: p.stat().st_mtime)
        run_dir = candidates[-1] if candidates else project

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"

    print(f"\n[TRAIN] Training complete ✓")
    print(f"  Best weights : {best_pt}")
    return best_pt


# ════════════════════════════════════════════════════════════════════════════
# Evaluation on Test Split
# ════════════════════════════════════════════════════════════════════════════

def evaluate_and_visualise(
    best_pt: Path,
    data_yaml: Path = DATA_YAML,
    imgsz: int = DEFAULT_IMGSZ,
    eval_dir: Path = EVAL_DIR,
) -> None:
    """Run validation on test split, log mAP, and save prediction overlays."""

    from ultralytics import YOLO

    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[EVAL] Loading model from {best_pt}")
    model = YOLO(str(best_pt))

    # ── Validation metrics ───────────────────────────────────────────────────
    print("[EVAL] Running validation on test split …")
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=1,
        verbose=True,
    )

    map50 = metrics.box.map50
    map5095 = metrics.box.map
    print(f"\n[EVAL] mAP@0.5     = {map50:.4f}")
    print(f"[EVAL] mAP@0.5:0.95 = {map5095:.4f}")

    # Per-class AP
    if hasattr(metrics.box, "ap_class_index") and hasattr(metrics.box, "ap50"):
        from src.cv_segmentation.prepare_dataset import TARGET_CLASSES
        print("\n[EVAL] Per-class AP@0.5:")
        for i, ap in enumerate(metrics.box.ap50):
            cls_name = TARGET_CLASSES[int(metrics.box.ap_class_index[i])] \
                if i < len(metrics.box.ap_class_index) else f"class_{i}"
            print(f"  {cls_name:15s} : {ap:.4f}")

    # ── Prediction overlays on test images ───────────────────────────────────
    print(f"\n[EVAL] Generating prediction overlays → {eval_dir}")

    import yaml as _yaml
    with data_yaml.open() as f:
        cfg = _yaml.safe_load(f)
    test_img_dir = Path(cfg["path"]) / cfg.get("test", "images/test")

    test_images = sorted(
        p for p in test_img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    for img_path in test_images:
        preds = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=0.25,
            save=False,
            verbose=False,
        )
        for r in preds:
            plotted = r.plot()   # numpy BGR array with boxes drawn
            import cv2
            out_path = eval_dir / f"pred_{img_path.name}"
            cv2.imwrite(str(out_path), plotted)
            print(f"  [EVAL] {out_path.name}")

    print(f"\n[EVAL] Evaluation complete ✓")
    print(f"  Overlays saved to: {eval_dir}")


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DocLayout-YOLO for Sanskrit commentary segmentation.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS,
                        help="Starting weights: 'doclayout_yolo', 'yolov8s.pt', or a local .pt")
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--name", default="sanskrit_layout")
    parser.add_argument("--eval-only", type=Path, default=None, metavar="BEST_PT",
                        help="Skip training; just evaluate a pre-trained best.pt")
    args = parser.parse_args()

    if args.eval_only:
        evaluate_and_visualise(args.eval_only, data_yaml=args.data, imgsz=args.imgsz)
    else:
        best_pt = train(
            weights=args.weights,
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            name=args.name,
        )
        evaluate_and_visualise(best_pt, data_yaml=args.data, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
