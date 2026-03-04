"""
Convert raw DOTA v1.5 labels → YOLO OBB format, then tile with split_trainval.

DOTA format:  x1 y1 x2 y2 x3 y3 x4 y4 class_name difficult  (absolute pixels)
YOLO OBB:     class_idx x1 y1 x2 y2 x3 y3 x4 y4             (normalized 0-1)
"""
from pathlib import Path
from PIL import Image
import numpy as np

# ── DOTA v1.5 class list (order matters — becomes class index) ──────────────
CLASSES = [
    "plane", "ship", "storage-tank", "baseball-diamond", "tennis-court",
    "basketball-court", "ground-track-field", "harbor", "bridge",
    "large-vehicle", "small-vehicle", "helicopter", "roundabout",
    "soccer-ball-field", "swimming-pool", "container-crane",
]

# Normalise multi-word / spaced variants to canonical hyphenated name
ALIAS = {
    "storage tank":       "storage-tank",
    "baseball diamond":   "baseball-diamond",
    "tennis court":       "tennis-court",
    "basketball court":   "basketball-court",
    "ground track field": "ground-track-field",
    "large vehicle":      "large-vehicle",
    "small vehicle":      "small-vehicle",
    "soccer ball field":  "soccer-ball-field",
    "swimming pool":      "swimming-pool",
    "container crane":    "container-crane",
}
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}


def convert_dota_label(lb_path: Path, im_path: Path, out_path: Path) -> int:
    """Convert one DOTA label file to YOLO OBB and write to out_path.
    Returns number of skipped lines."""
    im = Image.open(im_path)
    w, h = im.size
    im.close()

    lines = lb_path.read_text(encoding="utf-8").strip().splitlines()
    out_lines = []
    skipped = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("imagesource") or line.startswith("gsd"):
            continue  # skip DOTA header lines

        parts = line.split()
        if len(parts) < 10:
            skipped += 1
            continue

        # Coordinates (first 8 tokens) + class name + difficult flag
        try:
            coords = list(map(float, parts[:8]))
        except ValueError:
            skipped += 1
            continue

        difficult = parts[-1]
        # Class name is everything between coords and difficult flag
        class_raw = " ".join(parts[8:-1]).lower().strip()
        class_name = ALIAS.get(class_raw, class_raw)

        if class_name not in CLASS2IDX:
            skipped += 1
            continue

        class_idx = CLASS2IDX[class_name]

        # Normalise coordinates
        norm = []
        for i, v in enumerate(coords):
            norm.append(v / w if i % 2 == 0 else v / h)

        # Clamp to [0, 1]
        norm = [max(0.0, min(1.0, v)) for v in norm]

        out_lines.append(
            f"{class_idx} " + " ".join(f"{v:.6f}" for v in norm)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return skipped


def convert_split(data_root: Path, split: str):
    im_dir  = data_root / "images"  / split
    lb_dir  = data_root / "labels"  / split
    out_dir = data_root / "labels_yolo" / split

    im_files = sorted(im_dir.glob("*.png"))
    total_skip = 0
    print(f"Converting {len(im_files)} {split} files ...")

    for im_path in im_files:
        lb_path  = lb_dir  / (im_path.stem + ".txt")
        out_path = out_dir / (im_path.stem + ".txt")
        if not lb_path.exists():
            print(f"  WARNING: no label for {im_path.name}")
            continue
        total_skip += convert_dota_label(lb_path, im_path, out_path)

    print(f"  Done. Skipped {total_skip} malformed lines.")
    return out_dir


if __name__ == "__main__":
    base = Path(r"c:\Users\sanjay\matr\dota_train\dataset_raw")

    train_out = convert_split(base, "train")
    val_out   = convert_split(base, "val")

    # Replace labels/ with labels_yolo/ so split_trainval sees YOLO format
    import shutil
    for split in ["train", "val"]:
        old = base / "labels" / split
        new = base / "labels_yolo" / split
        shutil.rmtree(old)
        shutil.copytree(new, old)
        print(f"Replaced labels/{split} with YOLO OBB format")

    # Quick sanity check: first line of P0000.txt
    sample = base / "labels" / "train" / "P0000.txt"
    if sample.exists():
        print("\nSample converted label (P0000.txt, first 3 lines):")
        print("\n".join(sample.read_text().splitlines()[:3]))

    print("\n=== Conversion complete — ready for split_trainval ===")
