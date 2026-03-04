"""
Post-split fix: clamp any OBB coordinates outside [0, 1] in the split label files.
Run this once after split_dota.py completes.
"""
from pathlib import Path

split_dir = Path(r"c:\Users\sanjay\matr\dota_train\dataset_split")
fixed = 0
skipped = 0

for split in ["train", "val"]:
    lbl_dir = split_dir / "labels" / split
    files = list(lbl_dir.glob("*.txt"))
    print(f"Processing {len(files)} {split} label files...")

    for f in files:
        lines = f.read_text(encoding="utf-8").strip().splitlines()
        new_lines = []
        changed = False
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 9:
                skipped += 1
                continue
            cls = parts[0]
            try:
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                skipped += 1
                continue
            clamped = [max(0.0, min(1.0, v)) for v in coords]
            if clamped != coords:
                changed = True
                fixed += 1
            new_lines.append(cls + " " + " ".join(f"{v:.6f}" for v in clamped))
        f.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    print(f"  Done.")

print(f"\nCoordinates clamped in {fixed} annotation lines.")
print(f"Malformed lines skipped: {skipped}")
print("=== Labels cleaned — ready to restart training ===")
