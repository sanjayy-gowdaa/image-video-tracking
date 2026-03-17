"""
fast_val_plots.py
-----------------
Generate approximate PR / F1 / P / R curve plots using a small random
sample from the val split.  Completes in ~1-2 min on RTX 4060.

Saves graphs to:  runs/obb/fast_val/
"""

import random
import shutil
import tempfile
from pathlib import Path


# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH   = Path("c:/Users/sanjay/matr/dota_train/yolov8m-obb.pt")
DATASET_ROOT = Path("c:/Users/sanjay/matr/dota_train/dataset_split")
VAL_IMAGES   = DATASET_ROOT / "images" / "val"
VAL_LABELS   = DATASET_ROOT / "labels" / "val"
SAMPLE_SIZE  = 300
RANDOM_SEED  = 42
BATCH_SIZE   = 64
HALF         = True          # FP16 — 2x faster on RTX 4060


if __name__ == "__main__":
    from ultralytics import YOLO

    # ── Sample images ─────────────────────────────────────────────────────────
    random.seed(RANDOM_SEED)
    all_imgs = sorted(VAL_IMAGES.glob("*.*"))
    sample   = random.sample(all_imgs, min(SAMPLE_SIZE, len(all_imgs)))
    print(f"[fast_val] Sampled {len(sample)} / {len(all_imgs)} val images")

    # ── Create a temp directory with hard-links ────────────────────────────────
    tmp_dir   = Path(tempfile.mkdtemp(prefix="fast_val_"))
    tmp_imgs  = tmp_dir / "images" / "val"
    tmp_lbls  = tmp_dir / "labels" / "val"
    tmp_imgs.mkdir(parents=True)
    tmp_lbls.mkdir(parents=True)

    for img in sample:
        dst = tmp_imgs / img.name
        try:
            dst.hardlink_to(img)
        except Exception:
            shutil.copy2(img, dst)
        lbl = VAL_LABELS / img.with_suffix(".txt").name
        if lbl.exists():
            dst_lbl = tmp_lbls / lbl.name
            try:
                dst_lbl.hardlink_to(lbl)
            except Exception:
                shutil.copy2(lbl, dst_lbl)

    # ── Write mini YAML ───────────────────────────────────────────────────────
    mini_yaml = tmp_dir / "mini_val.yaml"
    mini_yaml.write_text(f"""
path: {tmp_dir.as_posix()}
train: images/val
val:   images/val

nc: 16
names:
  0: plane
  1: ship
  2: storage-tank
  3: baseball-diamond
  4: tennis-court
  5: basketball-court
  6: ground-track-field
  7: harbor
  8: bridge
  9: large-vehicle
  10: small-vehicle
  11: helicopter
  12: roundabout
  13: soccer-ball-field
  14: swimming-pool
  15: container-crane
""")

    # ── Run val ───────────────────────────────────────────────────────────────
    print(f"[fast_val] Running validation on {len(sample)} images (batch={BATCH_SIZE}, half={HALF}) ...")
    model = YOLO(str(MODEL_PATH))
    results = model.val(
        data=str(mini_yaml),
        split="val",
        batch=BATCH_SIZE,
        half=HALF,
        plots=True,
        save_dir=Path("c:/Users/sanjay/matr/dota_train/runs/obb/fast_val"),
        verbose=True,
    )

    print("\n[fast_val] Done!")
    print(f"  mAP@0.5      = {results.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 = {results.box.map:.4f}")
    print(f"  Precision    = {results.box.mp:.4f}")
    print(f"  Recall       = {results.box.mr:.4f}")
    print("\n  Graphs saved to: runs/obb/fast_val/")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

