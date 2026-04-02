"""
result_utils.py
---------------
Post-processing helpers for the detection pipeline:

  * deduplicate_ground()   – merge Orion + COCO overlapping boxes (prefer Orion)
  * annotate_image()       – draw detections on image (OBB or AABB)
  * print_summary()        – pretty-print detections to stdout
  * top_k()                – return top-K highest-confidence detections
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np


# ──────────────────────────── colour palette ────────────────────────────────

# Source-specific colours (BGR)
_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "dota-obb": (0,   200, 0),    # green  – aerial OBB
    "orion":    (0,   80,  255),  # orange – military vehicles
    "coco":     (200, 0,   200),  # purple – coco supplement
}
_DEFAULT_COLOUR = (200, 200, 0)   # cyan fallback


def _colour(source: str) -> Tuple[int, int, int]:
    return _COLOURS.get(source, _DEFAULT_COLOUR)


# ───────────────────────── IoU for AABB boxes ───────────────────────────────

def _iou_xyxy(a: List[float], b: List[float]) -> float:
    """Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
    iw  = max(0.0, ix2 - ix1)
    ih  = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


# ──────────────────────── deduplication (ground) ────────────────────────────

def deduplicate_ground(
    detections: List[Dict],
    iou_threshold: float = 0.50,
) -> List[Dict]:
    """
    Merge overlapping detections from Orion and COCO on ground images.

    Rule: if an Orion box and a COCO box overlap (IoU > threshold),
    keep the Orion box and discard the COCO box.
    Non-overlapping COCO boxes are kept.

    Only operates on AABB (xyxy) boxes;
    OBB detections pass through unchanged.
    """
    orion = [d for d in detections if d["source"] == "orion"]
    coco  = [d for d in detections if d["source"] == "coco"]
    other = [d for d in detections if d["source"] not in ("orion", "coco")]

    kept_coco = []
    for cd in coco:
        cb = cd["box"]
        suppressed = False
        for od in orion:
            ob = od["box"]
            if _iou_xyxy(cb, ob) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept_coco.append(cd)

    return orion + kept_coco + other


# ────────────────────────────── annotation ──────────────────────────────────

def annotate_image(
    image: "str | np.ndarray",
    detections: List[Dict],
    view: str = "unknown",
    classifier_result=None,
    line_thickness: int = 1,
    font_scale: float = 0.22,
) -> np.ndarray:
    """
    Draw bounding boxes + labels on the image.

    Parameters
    ----------
    image             : BGR numpy array or file path string
    detections        : list of detection dicts from model_registry.predict()
    view              : "aerial" or "ground" (shown in top-left banner)
    classifier_result : ClassificationResult from view_classifier (optional)
    line_thickness    : box line thickness in pixels
    font_scale        : font size scale

    Returns
    -------
    Annotated BGR numpy array
    """
    if isinstance(image, (str,)):
        from pathlib import Path
        img = cv2.imread(str(image))
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image}")
    else:
        img = image.copy()

    h, w = img.shape[:2]

    for det in detections:
        colour = _colour(det["source"])
        
        # Override colour to cyan if GPS coordinates exist
        if det.get("lat") is not None:
            colour = (255, 255, 0)  # BGR Cyan

        label  = f"{det['label']} {det['conf']:.2f}"
        if det.get("lat") is not None:
            label += f" | {det['lat']:.4f}, {det['lon']:.4f}"

        if det.get("box_type") == "obb":
            # OBB: box is [[x0,y0],[x1,y1],[x2,y2],[x3,y3]]
            pts = np.array(det["box"], dtype=np.float32).reshape(-1, 2).astype(int)
            cv2.polylines(img, [pts], isClosed=True, color=colour, thickness=line_thickness)
            tx, ty = pts[0]
        else:
            # AABB: box is [x1, y1, x2, y2]
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, line_thickness)
            tx, ty = x1, y1

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty_bg = max(ty - 4, th + 4)
        cv2.rectangle(img, (tx, ty_bg - th - 4), (tx + tw + 4, ty_bg), colour, -1)
        cv2.putText(img, label, (tx + 2, ty_bg - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    # ── top-left banner ──
    if classifier_result is not None:
        banner = (
            f"{view.upper()}  score={classifier_result.groundedness_score:.2f}"
            f"  sky={classifier_result.sky_score:.2f}"
            f"  horiz={classifier_result.horizon_score:.2f}"
            f"  tex={classifier_result.texture_score:.2f}"
        )
    else:
        banner = f"{view.upper()}  detections={len(detections)}"

    banner_colour = (0, 180, 0) if view == "aerial" else (0, 100, 255)
    (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
    cv2.rectangle(img, (0, 0), (bw + 8, bh + 8), (20, 20, 20), -1)
    cv2.putText(img, banner, (4, bh + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, banner_colour, 1, cv2.LINE_AA)

    return img


# ─────────────────────────── threat analysis ────────────────────────────────

class ThreatAnalyzer:
    """Evaluates threat level based on detection classes, counts, and confidences."""
    
    # Base weights by label (0=none, 1=low, 2=medium, 3=high)
    WEIGHTS = {
        # Aerial targets
        "bridge": 2, "harbor": 2, "ship": 2, "large-vehicle": 2,
        "helicopter": 3, "plane": 3,
        
        # Ground targets (Orion)
        "tank": 3, "armored-vehicle": 3, "military-truck": 3, 
        "artillery": 3, "infantry": 3, "drone": 3,
        
        # Ground targets (COCO supplement)
        "car": 1, "truck": 1, "bus": 1, "train": 1, "boat": 1
    }

    LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    @classmethod
    def analyze(cls, detections: List[Dict], view: str) -> Dict:
        if not detections:
            return {
                "threat_level": "LOW",
                "threat_score": 0.0,
                "summary": f"No threats detected in {view} view. Clear.",
                "breakdown": [],
                "recommendation": "Normal operations."
            }

        score = 0.0
        breakdown = []
        
        # Group by label
        groups = {}
        for d in detections:
            groups.setdefault(d["label"], []).append(d["conf"])
            
        # Calculate threat score
        highest_weight = 0
        for label, confs in groups.items():
            count = len(confs)
            avg_conf = sum(confs) / count
            
            # Base weight
            base_w = cls.WEIGHTS.get(label, 0)
            
            # Contextual escalation
            w = base_w
            if view == "aerial" and label == "harbor" and count > 3:
                w = max(w, 3) # Heavy naval activity
                
            # Count escalation: +1 weight for every 5 objects of same type 
            # (capped at +2 to prevent unbounded scores)
            count_bonus = min(2, count // 5)
            w = min(4, w + count_bonus)
            
            # High confidence bonus
            if avg_conf > 0.85:
                w += 0.5
                
            highest_weight = max(highest_weight, base_w)
            
            if w > 0:
                score += w
                breakdown.append({
                    "label": label,
                    "count": count,
                    "weight": "HIGH" if base_w >= 3 else "MEDIUM" if base_w == 2 else "LOW",
                    "avg_conf": round(avg_conf, 3)
                })

        # Normalize score (0 to 1 range, capping at 1.0)
        # A score of 10.0+ is considered CRITICAL
        norm_score = min(1.0, score / 10.0)
        
        # Determine level
        if norm_score >= 0.80 or highest_weight >= 3:
            level = "CRITICAL"
        elif norm_score >= 0.50 or highest_weight >= 2:
            level = "HIGH"
        elif norm_score >= 0.20 or highest_weight >= 1:
            level = "MEDIUM"
        else:
            level = "LOW"
            
        # Generate summary
        total_targets = sum(b["count"] for b in breakdown)
        summary = f"{total_targets} target(s) of interest detected in {view} view."
        
        if level == "CRITICAL":
            rec = "IMMEDIATE ACTION REQUIRED. High-value targets identified."
        elif level == "HIGH":
            rec = "Monitor closely. Significant tactical assets present."
        elif level == "MEDIUM":
            rec = "Routine surveillance. Medium-value targets present."
        else:
            rec = "Normal operations. Minimum threat detected."

        # Sort breakdown by weight (count as tiebreaker)
        breakdown.sort(key=lambda b: (
            {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(b["weight"], 0), 
            b["count"]
        ), reverse=True)

        return {
            "threat_level": level,
            "threat_score": round(norm_score, 3),
            "summary": summary,
            "breakdown": breakdown,
            "recommendation": rec
        }


def analyze_threat(detections: List[Dict], view: str) -> Dict:
    """Public wrapper for ThreatAnalyzer"""
    return ThreatAnalyzer.analyze(detections, view)


# ──────────────────────────── utility helpers ───────────────────────────────

def top_k(detections: List[Dict], k: int = 5) -> List[Dict]:
    """Return top-K detections sorted by confidence (descending)."""
    return sorted(detections, key=lambda d: d["conf"], reverse=True)[:k]


def print_summary(result: Dict, top: int = 10) -> None:
    """Pretty-print a pipeline result dict to stdout."""
    view  = result.get("view", "?")
    dets  = result.get("detections", [])
    path  = result.get("image_path", "?")

    print(f"\n{'─'*60}")
    print(f"  Image : {path}")
    print(f"  View  : {view.upper()}")
    print(f"  Detections ({len(dets)} total, showing top {min(top, len(dets))}):")
    print(f"{'─'*60}")

    for d in top_k(dets, top):
        box_str = (
            f"OBB  corners={len(d['box'])}"
            if d.get("box_type") == "obb"
            else f"AABB [{', '.join(f'{v:.0f}' for v in d['box'])}]"
        )
        print(f"  [{d['source']:8s}] {d['label']:22s}  conf={d['conf']:.3f}  {box_str}")

    if not dets:
        print("  (no detections)")
    print(f"{'─'*60}\n")


def group_by_label(detections: List[Dict]) -> Dict[str, List[Dict]]:
    """Group detections by label name for easy counting."""
    groups: Dict[str, List[Dict]] = {}
    for d in detections:
        groups.setdefault(d["label"], []).append(d)
    return dict(sorted(groups.items(), key=lambda kv: -len(kv[1])))


def count_summary(detections: List[Dict]) -> Dict[str, int]:
    """Return {label: count} sorted by count descending."""
    return {k: len(v) for k, v in group_by_label(detections).items()}
