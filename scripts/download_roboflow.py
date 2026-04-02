"""
download_roboflow.py
--------------------
Downloads the ground-level military image dataset from Roboflow and
organises images into:
    view_classifier_data/ground/   ← all downloaded images

Then auto-samples aerial tiles from dataset_split into:
    view_classifier_data/aerial/   ← 500 random DOTA tiles
"""

import shutil
import random
import os
from pathlib import Path

from roboflow import Roboflow

# ─────────────────────────── config ──────────────────────────────────────────

API_KEY       = os.getenv("ROBOFLOW_API_KEY", "")
WORKSPACE     = "sanjays-workspace-7qdou"
PROJECT       = "my-first-project-ycghr"
VERSION       = 1

BASE          = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR  = BASE / "rf_download"
GROUND_DIR    = BASE / "view_classifier_data" / "ground"
AERIAL_DIR    = BASE / "view_classifier_data" / "aerial"
AERIAL_SRC    = BASE / "dataset_split" / "images" / "train"
AERIAL_SAMPLE = 500        # how many aerial tiles to copy

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not API_KEY:
    raise RuntimeError("ROBOFLOW_API_KEY is not set. Export it before running this script.")

# ─────────────────────────── Step 1: connect ─────────────────────────────────

print("Connecting to Roboflow...")
rf      = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
print(f"  Project : {project.name}")

versions  = project.versions()
available = [v.version for v in versions]
print(f"  Versions: {available}")

if not available:
    print("  No version found — generating one (no augmentation)...")
    project.generate_version(settings={"augmentation": {}, "preprocessing": {}})
    import time
    print("  Waiting 15s for version to be ready...")
    time.sleep(15)
    versions  = project.versions()
    available = [v.version for v in versions]
    print(f"  Versions after generate: {available}")

ver_to_use = VERSION if VERSION in available else max(available)
print(f"  Using version: {ver_to_use}")

# ─────────────────────────── Step 2: download ────────────────────────────────

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

import time, requests, zipfile, io

# ── Poll until version finishes generating ────────────────────────────────
print(f"\nPolling until version {ver_to_use} is ready (may take 1-3 min)...")
for attempt in range(60):    # max 5 minutes
    resp = requests.get(
        f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/{ver_to_use}/folder",
        params={"api_key": API_KEY},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    # Still generating → {'progress': <0-100>}
    if "progress" in data and "export" not in data:
        pct = data.get("progress", 0)
        print(f"  [{attempt+1:02d}] generating... {pct:.0f}%")
        time.sleep(5)
        continue

    # Find download URL
    download_url = None
    if "export" in data:
        exp = data["export"]
        download_url = exp.get("link") or exp.get("url")
    if download_url:
        print(f"\n  Ready! Download URL obtained.")
        break
    # Unexpected response — show it
    print(f"  Unexpected response: {data}")
    time.sleep(5)
else:
    raise TimeoutError("Version never finished generating after 5 minutes.")

# ── Download zip ──────────────────────────────────────────────────────────
print(f"Downloading dataset zip...")
zip_resp = requests.get(download_url, timeout=300)
zip_resp.raise_for_status()
print(f"  Downloaded {len(zip_resp.content) / 1024:.0f} KB")

print(f"Extracting to {DOWNLOAD_DIR}...")
with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as z:
    names = z.namelist()
    z.extractall(DOWNLOAD_DIR)
print(f"  Extracted {len(names)} files")

dataset_location = DOWNLOAD_DIR

# ─────────────────────────── Step 3: copy ground images ──────────────────────

GROUND_DIR.mkdir(parents=True, exist_ok=True)

src_root = Path(dataset_location)
ground_copied = 0
skipped       = 0

for img in src_root.rglob("*"):
    if img.suffix.lower() in IMG_EXTS:
        dst_file = GROUND_DIR / img.name
        # avoid collisions with same-name files from train/valid/test sub-folders
        if dst_file.exists():
            dst_file = GROUND_DIR / f"{img.parent.name}_{img.name}"
        shutil.copy(img, dst_file)
        ground_copied += 1

print(f"\nGround images copied: {ground_copied} → {GROUND_DIR}")

# ─────────────────────────── Step 4: sample aerial tiles ─────────────────────

AERIAL_DIR.mkdir(parents=True, exist_ok=True)

if AERIAL_SRC.exists():
    all_tiles = [p for p in AERIAL_SRC.iterdir() if p.suffix.lower() in IMG_EXTS]
    sample    = random.sample(all_tiles, min(AERIAL_SAMPLE, len(all_tiles)))
    for p in sample:
        shutil.copy(p, AERIAL_DIR / p.name)
    print(f"Aerial tiles sampled : {len(sample)} → {AERIAL_DIR}")
else:
    print(f"WARNING: aerial source not found at {AERIAL_SRC}")
    print("  Manually copy aerial images to:", AERIAL_DIR)

# ─────────────────────────── Summary ─────────────────────────────────────────

print("\n=== view_classifier_data ready ===")
print(f"  aerial/  : {len(list(AERIAL_DIR.iterdir()))} images")
print(f"  ground/  : {len(list(GROUND_DIR.iterdir()))} images")
print("\nNext step: run train_view_classifier.py")
