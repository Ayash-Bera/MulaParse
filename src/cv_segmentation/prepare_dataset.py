"""
Phase 4 — Dataset Splitter for YOLO Layout Segmentation
========================================================
Takes Label Studio YOLO-export (images + labels with 8-class IDs) and:
  1. Remaps class IDs  →  5-class scheme (mula/tika/header/page_number/footnote)
  2. Drops annotation rows whose class is a metadata flag (mixed_block, etc.)
  3. Shuffles with seed 42, splits 75 / 15 / 10 → train / val / test
  4. Writes data/yolo_dataset/{images,labels}/{train,val,test}/
  5. Generates data/yolo_dataset/data.yaml

Usage:
    python src/cv_segmentation/prepare_dataset.py                 # from project root
    python src/cv_segmentation/prepare_dataset.py --source <dir>  # custom source
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SRC  = PROJECT_ROOT / "data" / "yolo_dataset"
DST_ROOT     = PROJECT_ROOT / "data" / "yolo_dataset"

# ── Target 5-class scheme ─────────────────────────────────────────────────────
# Order matches annotation_protocol.md §2 and Label Studio config
TARGET_CLASSES: list[str] = ["mula", "tika", "header", "page_number", "footnote"]
TARGET_ID: dict[str, int] = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

# ── Label Studio 8-class export mapping (from classes.txt) ────────────────────
# 0=footnote 1=header 2=mixed_block 3=mula 4=multi_verse
# 5=page_number 6=tie_breaker_left_start 7=tika
LS_CLASSES: list[str] = [
    "footnote", "header", "mixed_block", "mula",
    "multi_verse", "page_number", "tie_breaker_left_start", "tika",
]

# Map old_id → new_id (None = drop the row)
_REMAP: dict[int, int | None] = {}
for old_idx, old_name in enumerate(LS_CLASSES):
    _REMAP[old_idx] = TARGET_ID.get(old_name)  # None if metadata-only class

SPLIT_RATIOS = {"train": 0.75, "val": 0.15, "test": 0.10}
SEED = 42


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _collect_pairs(src: Path) -> list[tuple[Path, Path]]:
    """Find all (image, label) pairs under *src*, searching all subdirs."""
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images: dict[str, Path] = {}
    labels: dict[str, Path] = {}

    for p in src.rglob("*"):
        if p.suffix.lower() in img_exts:
            images[p.stem] = p
        elif p.suffix.lower() == ".txt" and p.name != "classes.txt":
            labels[p.stem] = p

    # Only keep stems that have BOTH image and label
    common = sorted(set(images) & set(labels))
    return [(images[s], labels[s]) for s in common]


def _remap_label_file(src_label: Path, dst_label: Path) -> int:
    """Remap class IDs; drop metadata-only rows.  Returns kept-row count."""
    return _remap_label_text(src_label.read_text(), dst_label)


def _remap_label_text(raw_text: str, dst_label: Path) -> int:
    """Remap class IDs from raw text; drop metadata-only rows.  Returns kept-row count."""
    kept = 0
    lines_out: list[str] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(parts[0])
        new_id = _REMAP.get(old_id)
        if new_id is None:
            continue  # metadata flag — skip
        parts[0] = str(new_id)
        lines_out.append(" ".join(parts))
        kept += 1

    dst_label.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))
    return kept


def _write_data_yaml(dst: Path) -> Path:
    """Generate YOLO-format data.yaml."""
    data = {
        "path":  str(dst.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(TARGET_CLASSES),
        "names": TARGET_CLASSES,
    }
    yaml_path = dst / "data.yaml"
    with yaml_path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    return yaml_path


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def prepare_dataset(
    src: Path = DEFAULT_SRC,
    dst: Path = DST_ROOT,
    seed: int = SEED,
    ratios: dict[str, float] = SPLIT_RATIOS,
) -> Path:
    """Shuffle, remap, split, and write the YOLO dataset.  Returns data.yaml path."""

    pairs = _collect_pairs(src)
    if not pairs:
        raise FileNotFoundError(f"No image+label pairs found under {src}")

    print(f"[PREP] Found {len(pairs)} image+label pairs")
    print(f"[PREP] Remapping {len(LS_CLASSES)}-class → {len(TARGET_CLASSES)}-class scheme")
    print(f"[PREP] Splits: {ratios}  seed={seed}")

    # ── Shuffle ──────────────────────────────────────────────────────────────
    rng = random.Random(seed)
    rng.shuffle(pairs)

    # ── Split ────────────────────────────────────────────────────────────────
    n = len(pairs)
    n_train = round(n * ratios["train"])
    n_val   = round(n * ratios["val"])
    # test gets the remainder
    splits: dict[str, list[tuple[Path, Path]]] = {
        "train": pairs[:n_train],
        "val":   pairs[n_train:n_train + n_val],
        "test":  pairs[n_train + n_val:],
    }

    # ── Read all label content into memory first (source dirs may == dst) ────
    label_contents: dict[str, str] = {}
    image_bytes: dict[str, bytes] = {}
    for img_path, lbl_path in pairs:
        label_contents[str(lbl_path)] = lbl_path.read_text()
        image_bytes[str(img_path)] = img_path.read_bytes()

    # ── Write ────────────────────────────────────────────────────────────────
    total_rows_kept = 0
    total_rows_dropped = 0

    for split_name, split_pairs in splits.items():
        img_dir = dst / "images" / split_name
        lbl_dir = dst / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # Clean existing files in dst dirs
        for old in img_dir.iterdir():
            old.unlink()
        for old in lbl_dir.iterdir():
            old.unlink()

        for img_path, lbl_path in split_pairs:
            dst_img = img_dir / img_path.name
            dst_lbl = lbl_dir / (img_path.stem + ".txt")

            # Write image from cache
            dst_img.write_bytes(image_bytes[str(img_path)])

            # Remap labels from cached content
            raw_text = label_contents[str(lbl_path)]
            kept = _remap_label_text(raw_text, dst_lbl)
            total_rows_kept += kept

            # Count dropped
            orig_count = sum(1 for line in raw_text.splitlines() if line.strip())
            total_rows_dropped += orig_count - kept

        print(f"  {split_name:5s}: {len(split_pairs):3d} images → {img_dir}")

    print(f"\n[PREP] Annotation rows: {total_rows_kept} kept, {total_rows_dropped} dropped (metadata flags)")

    # ── Write data.yaml ──────────────────────────────────────────────────────
    yaml_path = _write_data_yaml(dst)
    print(f"[PREP] Wrote {yaml_path}")

    # ── Write updated classes.txt ─────────────────────────────────────────────
    classes_path = dst / "classes.txt"
    classes_path.write_text("\n".join(TARGET_CLASSES) + "\n")
    print(f"[PREP] Wrote {classes_path}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n[PREP] Dataset ready ✓")
    print(f"  Classes: {TARGET_CLASSES}")
    print(f"  YAML:    {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset for layout segmentation.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SRC,
                        help="Source directory with Label Studio YOLO export.")
    parser.add_argument("--dest", type=Path, default=DST_ROOT,
                        help="Destination root for the split dataset.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    prepare_dataset(src=args.source, dst=args.dest, seed=args.seed)


if __name__ == "__main__":
    main()
