"""
model_registry.py
-----------------
Lazy-loading model registry for the aerial/ground detection pipeline.

Models
------
  aerial_model  →  yolov8m-obb.pt   (DOTA 16-class OBB, task=obb)
  ground_model  →  orion12l.pt      (Orion 4-class military, task=detect)
  coco_model    →  yolo26lcoco.pt   (COCO 80-class, task=detect)

Public API
----------
  predict(image_path, view)  →  PipelineResult
      view: "aerial"  →  aerial_model only
      view: "ground"  →  ground_model + coco_model (filtered to 7 classes)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


# ───────────────────────────── model paths ──────────────────────────────────

_BASE = Path(__file__).parent

AERIAL_MODEL_PATH = _BASE / "yolov8m-obb.pt"
GROUND_MODEL_PATH = _BASE / "orion12l.pt"
COCO_MODEL_PATH   = _BASE / "yolo26lcoco.pt"
DRONE_MODEL_PATH  = _BASE / "droneyolo.pt"

# ──────────────────────────── class label maps ──────────────────────────────

AERIAL_CLASSES: Dict[int, str] = {
    0:  "plane",
    1:  "ship",
    2:  "storage-tank",
    3:  "baseball-diamond",
    4:  "tennis-court",
    5:  "basketball-court",
    6:  "ground-track-field",
    7:  "harbor",
    8:  "bridge",
    9:  "large-vehicle",
    10: "small-vehicle",
    11: "helicopter",
    12: "roundabout",
    13: "soccer-ball-field",
    14: "swimming-pool",
    15: "container-crane",
}

ORION_CLASSES: Dict[int, str] = {
    0: "AFV",   # Armoured Fighting Vehicle
    1: "APC",   # Armoured Personnel Carrier
    2: "MEV",   # Military Engineering Vehicle
    3: "LAV",   # Light Armoured Vehicle
}

DRONE_CLASSES: Dict[int, str] = {
    0: "drone",
}

# COCO class indices to keep for ground-level military context
COCO_FILTER_IDS = {
    2:  "car",
    5:  "bus",
    7:  "truck",
    0:  "person",
    3:  "motorcycle",
    1:  "bicycle",
    8:  "boat",
}


# ─────────────────────────── lazy model store ───────────────────────────────

_cache: Dict[str, Any] = {}


def _load_model(key: str, path: Path, task: str) -> Any:
    """Load model on first call; return cached instance on subsequent calls."""
    if key not in _cache:
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                f"Make sure the .pt file is in {_BASE}"
            )
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("ultralytics is required: pip install ultralytics") from e

        print(f"[model_registry] Loading {key} from {path.name} ...")
        model = YOLO(str(path))
        _cache[key] = model
        print(f"[model_registry] {key} ready  (task={model.task})")
    return _cache[key]


def get_aerial_model():
    return _load_model("aerial", AERIAL_MODEL_PATH, "obb")


def get_ground_model():
    return _load_model("ground", GROUND_MODEL_PATH, "detect")


def get_coco_model():
    return _load_model("coco", COCO_MODEL_PATH, "detect")

def get_drone_model():
    return _load_model("drone", DRONE_MODEL_PATH, "detect")

# ─────────────────────────── detection helpers ──────────────────────────────

def _run_aerial(image_path: str, conf: float = 0.25, iou: float = 0.45) -> List[Dict]:
    """Run OBB model and return list of detection dicts."""
    model   = get_aerial_model()
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        verbose=False,
        device=0,
    )
    detections = []
    for r in results:
        if r.obb is None:
            continue
        boxes  = r.obb.xyxyxyxy.cpu().numpy()   # (N, 4, 2) rotated corners
        confs  = r.obb.conf.cpu().numpy()
        cls_ids = r.obb.cls.cpu().numpy().astype(int)
        for box, cf, cid in zip(boxes, confs, cls_ids):
            detections.append({
                "label":  AERIAL_CLASSES.get(cid, str(cid)),
                "conf":   round(float(cf), 4),
                "box":    box.tolist(),          # 4 corner points [[x,y], ...]
                "box_type": "obb",
                "source": "dota-obb",
                "class_id": int(cid),
            })
    return detections


def _run_orion(image_path: str, conf: float = 0.25, iou: float = 0.45) -> List[Dict]:
    """Run Orion military vehicle model."""
    model   = get_ground_model()
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        verbose=False,
        device=0,
    )
    detections = []
    for r in results:
        if r.boxes is None:
            continue
        boxes   = r.boxes.xyxy.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        # Use model's own names if available, else fall back to ORION_CLASSES
        names   = r.names if r.names else ORION_CLASSES
        for box, cf, cid in zip(boxes, confs, cls_ids):
            detections.append({
                "label":  names.get(cid, ORION_CLASSES.get(cid, str(cid))),
                "conf":   round(float(cf), 4),
                "box":    box.tolist(),          # [x1, y1, x2, y2]
                "box_type": "xyxy",
                "source": "orion",
                "class_id": int(cid),
            })
    return detections


def _run_drone(image_path: str, conf: float = 0.25, iou: float = 0.45) -> List[Dict]:
    """Run DRONEYOLO model."""
    model   = get_drone_model()
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        verbose=False,
        device=0,
    )
    detections = []
    for r in results:
        if r.boxes is None:
            continue
        boxes   = r.boxes.xyxy.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        for box, cf, cid in zip(boxes, confs, cls_ids):
            detections.append({
                "label":  DRONE_CLASSES.get(cid, str(cid)),
                "conf":   round(float(cf), 4),
                "box":    box.tolist(),          # [x1, y1, x2, y2]
                "box_type": "xyxy",
                "source": "droneyolo",
                "class_id": int(cid),
            })
    return detections


def _run_coco(image_path: str, conf: float = 0.20, iou: float = 0.45) -> List[Dict]:
    """Run COCO model and return only the filtered 7 relevant classes."""
    model   = get_coco_model()
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        verbose=False,
        device=0,
    )
    detections = []
    for r in results:
        if r.boxes is None:
            continue
        boxes   = r.boxes.xyxy.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        for box, cf, cid in zip(boxes, confs, cls_ids):
            if cid not in COCO_FILTER_IDS:
                continue   # drop irrelevant COCO classes
            detections.append({
                "label":  COCO_FILTER_IDS[cid],
                "conf":   round(float(cf), 4),
                "box":    box.tolist(),
                "box_type": "xyxy",
                "source": "coco",
                "class_id": int(cid),
            })
    return detections


# ─────────────────────────────── public API ─────────────────────────────────

def predict(
    image_path: "str | Path",
    view: str,
    conf_aerial: float = 0.25,
    conf_ground: float = 0.25,
    conf_coco:   float = 0.20,
    run_coco:    bool  = True,
) -> Dict:
    """
    Run the appropriate model(s) for the classified view.

    Parameters
    ----------
    image_path   : path to the image file
    view         : "aerial" or "ground"
    conf_aerial  : confidence threshold for the DOTA OBB model
    conf_ground  : confidence threshold for Orion
    conf_coco    : confidence threshold for COCO supplemental model
    run_coco     : if False, skip COCO even for ground images

    Returns
    -------
    dict with keys:
        image_path, view, detections (list of dicts)
    """
    image_path = str(image_path)

    if view == "drone":
        detections = _run_drone(image_path, conf=conf_aerial)
    elif view == "aerial":
        detections = _run_aerial(image_path, conf=conf_aerial)
    else:
        detections = _run_orion(image_path, conf=conf_ground)
        if run_coco:
            detections += _run_coco(image_path, conf=conf_coco)

    return {
        "image_path": image_path,
        "view":       view,
        "detections": detections,
    }
