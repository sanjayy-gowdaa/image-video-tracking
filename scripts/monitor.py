"""
Live training monitor for YOLOv8s-OBB DOTA training.
Run in a separate terminal: python monitor.py
Refreshes every 30 seconds.
"""
import time
import os
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs" / "yolov8s_dota15"
RESULTS_CSV = RUNS_DIR / "results.csv"
WEIGHTS_DIR = RUNS_DIR / "weights"

def clear():
    os.system("cls")

def read_results():
    if not RESULTS_CSV.exists():
        return None
    lines = RESULTS_CSV.read_text().strip().splitlines()
    if len(lines) < 2:
        return None
    headers = [h.strip() for h in lines[0].split(",")]
    rows = []
    for line in lines[1:]:
        vals = [v.strip() for v in line.split(",")]
        if len(vals) == len(headers):
            rows.append(dict(zip(headers, vals)))
    return headers, rows

def format_row(row):
    try:
        epoch   = row.get("epoch", "?")
        box     = float(row.get("train/box_loss", 0))
        cls     = float(row.get("train/cls_loss", 0))
        dfl     = float(row.get("train/dfl_loss", 0))
        map50   = float(row.get("metrics/mAP50(B)", 0))
        map5095 = float(row.get("metrics/mAP50-95(B)", 0))
        lr      = float(row.get("lr/pg0", 0))
        return (f"  Epoch {epoch:>4}  |  "
                f"box={box:.4f}  cls={cls:.4f}  dfl={dfl:.4f}  |  "
                f"mAP50={map50:.4f}  mAP50-95={map5095:.4f}  |  lr={lr:.6f}")
    except Exception:
        return f"  {row}"

def best_epoch(rows):
    best = None
    best_map = -1
    for r in rows:
        try:
            m = float(r.get("metrics/mAP50(B)", 0))
            if m > best_map:
                best_map = m
                best = r
        except Exception:
            pass
    return best, best_map

def check_weights():
    results = []
    for w in ["best.pt", "last.pt"]:
        p = WEIGHTS_DIR / w
        if p.exists():
            size_mb = p.stat().st_size / 1024 / 1024
            mtime = time.strftime("%H:%M:%S", time.localtime(p.stat().st_mtime))
            results.append(f"  {w:<10} {size_mb:.1f} MB  (saved {mtime})")
        else:
            results.append(f"  {w:<10} not yet saved")
    return results

print("Starting monitor... (Ctrl+C to stop)")
time.sleep(3)

while True:
    clear()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{'='*80}")
    print(f"  YOLOv8s-OBB  |  DOTA v1.5  |  RTX 4060  |  {now}")
    print(f"{'='*80}")

    data = read_results()
    if data is None:
        print("\n  Waiting for first epoch to complete...")
    else:
        headers, rows = data
        total_epochs = 100
        done = len(rows)

        print(f"\n  Progress: {done}/{total_epochs} epochs completed")
        print()

        # Table header
        print(f"  {'Epoch':>5}  | {'box_loss':>8}  {'cls_loss':>8}  {'dfl_loss':>8}  |"
              f"  {'mAP50':>7}  {'mAP50-95':>9}  |  lr")
        print(f"  {'-'*75}")

        # Show last 10 epochs
        for row in rows[-10:]:
            print(format_row(row))

        # Best epoch
        print()
        best, best_map = best_epoch(rows)
        if best:
            print(f"  Best so far: Epoch {best.get('epoch','?')}  mAP50={best_map:.4f}")

        # Estimate time remaining
        if done > 1:
            remaining = total_epochs - done
            print(f"  Epochs remaining: {remaining}")

    # Weights status
    print()
    print("  Saved weights:")
    for w in check_weights():
        print(w)

    print(f"\n{'='*80}")
    print("  Refreshing every 30s  |  Ctrl+C to stop")
    print(f"{'='*80}")

    try:
        time.sleep(30)
    except KeyboardInterrupt:
        print("\nMonitor stopped.")
        break
