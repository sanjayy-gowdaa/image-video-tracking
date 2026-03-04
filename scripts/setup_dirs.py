import shutil
from pathlib import Path

base = Path(r"c:\Users\sanjay\matr\dota_train")

# Create output structure
for d in ["dataset_raw/images/train", "dataset_raw/images/val",
          "dataset_raw/labels/train", "dataset_raw/labels/val"]:
    (base / d).mkdir(parents=True, exist_ok=True)

# --- Train images ---
src = base / "dataset/images"
dst = base / "dataset_raw/images/train"
files = list(src.glob("*.png"))
print(f"Copying {len(files)} train images...")
for f in files:
    shutil.copy2(f, dst / f.name)
print(f"  Done: {len(list(dst.glob('*.png')))} images in train/")

# --- Train labels ---
src = base / "dataset/labels"
dst = base / "dataset_raw/labels/train"
files = list(src.glob("*.txt"))
print(f"Copying {len(files)} train labels...")
for f in files:
    shutil.copy2(f, dst / f.name)
print(f"  Done: {len(list(dst.glob('*.txt')))} labels in train/")

# --- Val images ---
src = base / "part1-001/images"
dst = base / "dataset_raw/images/val"
files = list(src.glob("*.png"))
print(f"Copying {len(files)} val images...")
for f in files:
    shutil.copy2(f, dst / f.name)
print(f"  Done: {len(list(dst.glob('*.png')))} images in val/")

# --- Val labels ---
src = base / "val-20260302T061847Z-1-002/val/labelTxt-v1.5/DOTA-v1.5_val"
dst = base / "dataset_raw/labels/val"
files = list(src.glob("*.txt"))
print(f"Copying {len(files)} val labels...")
for f in files:
    shutil.copy2(f, dst / f.name)
print(f"  Done: {len(list(dst.glob('*.txt')))} labels in val/")

print("\n=== All done! dataset_raw is ready for splitting ===")
