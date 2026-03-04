"""
Fix DOTA label files:
- Remove header lines (imagesource / gsd)
- Normalize multi-word class names to hyphenated form
- Re-save in clean DOTA format expected by ultralytics split_trainval
"""
from pathlib import Path

# Map raw DOTA class names (with spaces or variations) to canonical form
CLASS_MAP = {
    "plane": "plane",
    "ship": "ship",
    "storage-tank": "storage-tank",
    "storage tank": "storage-tank",
    "baseball-diamond": "baseball-diamond",
    "baseball diamond": "baseball-diamond",
    "tennis-court": "tennis-court",
    "tennis court": "tennis-court",
    "basketball-court": "basketball-court",
    "basketball court": "basketball-court",
    "ground-track-field": "ground-track-field",
    "ground track field": "ground-track-field",
    "harbor": "harbor",
    "bridge": "bridge",
    "large-vehicle": "large-vehicle",
    "large vehicle": "large-vehicle",
    "small-vehicle": "small-vehicle",
    "small vehicle": "small-vehicle",
    "helicopter": "helicopter",
    "roundabout": "roundabout",
    "soccer-ball-field": "soccer-ball-field",
    "soccer ball field": "soccer-ball-field",
    "swimming-pool": "swimming-pool",
    "swimming pool": "swimming-pool",
    "container-crane": "container-crane",
    "container crane": "container-crane",
}

def fix_label_file(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    fixed = []
    skipped = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Skip DOTA header lines
        if line.startswith("imagesource") or line.startswith("gsd"):
            continue
        parts = line.split()
        # Must have at least 9 tokens: 8 coords + class (+ optional difficult)
        if len(parts) < 9:
            skipped += 1
            continue
        # Last token is difficulty flag (0 or 1), class is everything before it
        difficult = parts[-1]
        coords = parts[:8]
        class_raw = " ".join(parts[8:-1]).lower()
        class_name = CLASS_MAP.get(class_raw, class_raw.replace(" ", "-"))
        fixed.append(" ".join(coords + [class_name, difficult]))
    path.write_text("\n".join(fixed) + "\n", encoding="utf-8")
    return skipped

base = Path(r"c:\Users\sanjay\matr\dota_train\dataset_raw")
total_skipped = 0
for split in ["train", "val"]:
    lbl_dir = base / "labels" / split
    files = list(lbl_dir.glob("*.txt"))
    print(f"Processing {len(files)} {split} label files...")
    for f in files:
        total_skipped += fix_label_file(f)
    print(f"  Done: {split}")

print(f"\nTotal lines skipped (malformed): {total_skipped}")
print("=== Labels fixed! Ready to retry splitting ===")
