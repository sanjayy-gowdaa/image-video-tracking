"""
FastAPI backend — DOTA Inference Pipeline
  POST /predict          – single image (+ model_override)
  POST /predict/batch    – multiple images
  POST /predict/video    – video file → tracking → annotated output
  GET  /models           – list available models
  GET  /video/{filename} – serve annotated video
  GET  /health           – liveness probe
"""

import asyncio
import base64
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from functools import partial
from pathlib import Path
from typing import Optional

import aiofiles

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ── workspace on path ──────────────────────────────────────────────────────
WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from view_classifier import classify                                   # noqa: E402
from model_registry  import (                                         # noqa: E402
    predict,
    AERIAL_MODEL_PATH, GROUND_MODEL_PATH, COCO_MODEL_PATH,
    AERIAL_CLASSES, ORION_CLASSES, COCO_FILTER_IDS,
)
from result_utils    import (                                         # noqa: E402
    deduplicate_ground, annotate_image, count_summary, analyze_threat
)
from reid_utils      import (                                         # noqa: E402
    load_osnet, embed, extract_crop, FeatureGallery,
    merge_fragmented_ids, apply_merge_map,
)
from geo_utils       import (                                         # noqa: E402
    CameraTelemetry, pixel_to_gps, enrich_detections_with_geo, GeoAnnotator,
)
from zone_manager    import ZoneManager, ZoneAlert                    # noqa: E402

# ── video output dir ───────────────────────────────────────────────────────
VIDEO_DIR = WORKSPACE / "video_results"
VIDEO_DIR.mkdir(exist_ok=True)

# ── in-memory store for stream upload session ──────────────────────────────
_stream_store: dict = {}   # stream_id -> tmp_path

# ── global zone manager (singleton) ────────────────────────────────────────
_zone_manager: ZoneManager = ZoneManager()

# ── in-memory alert store (last 500 alerts) ────────────────────────────────
_alert_store: list = []
_MAX_ALERTS = 500

# ── active telemetry (set via POST /telemetry) ─────────────────────────────
_active_telemetry: dict = {}  # raw dict; converted to CameraTelemetry on demand


def _get_telemetry() -> Optional[CameraTelemetry]:
    """Build a CameraTelemetry from the active telemetry dict, or None."""
    t = _active_telemetry
    if not t or "lat" not in t:
        return None
    return CameraTelemetry(
        lat=float(t["lat"]),
        lon=float(t["lon"]),
        alt_m=float(t.get("alt_m", 300.0)),
        hfov_deg=float(t.get("hfov_deg", 60.0)),
        frame_w=int(t.get("frame_w", 1920)),
        frame_h=int(t.get("frame_h", 1080)),
        pitch_deg=float(t.get("pitch_deg", -90.0)),
        yaw_deg=float(t.get("yaw_deg", 0.0)),
        roll_deg=float(t.get("roll_deg", 0.0)),
        vfov_deg=t.get("vfov_deg"),
    )

# ── available models catalogue ─────────────────────────────────────────────
MODELS_CATALOGUE = [
    {
        "id":    "auto",
        "label": "AUTO (classifier decides)",
        "path":  None,
        "task":  None,
        "view":  "auto",
        "classes": [],
    },
    {
        "id":    "aerial",
        "label": "YOLOv8m-OBB — DOTA v1.5 (aerial)",
        "path":  str(AERIAL_MODEL_PATH),
        "task":  "obb",
        "view":  "aerial",
        "classes": list(AERIAL_CLASSES.values()),
    },
    {
        "id":    "orion",
        "label": "ORION 12L — Military ground vehicles",
        "path":  str(GROUND_MODEL_PATH),
        "task":  "detect",
        "view":  "ground",
        "classes": list(ORION_CLASSES.values()),
    },
    {
        "id":    "coco",
        "label": "YOLO26L-COCO — General objects (supplement)",
        "path":  str(COCO_MODEL_PATH),
        "task":  "detect",
        "view":  "ground",
        "classes": list(COCO_FILTER_IDS.values()),
    },
]

# ──────────────────────────────────────────────────────────────────────────
app = FastAPI(title="DOTA Inference API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────

def _to_float(v):
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    return v


def _make_serializable(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _clean_detections(raw: list) -> list:
    out = []
    for d in raw:
        det = {}
        for k, v in d.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                det[k] = v
            elif isinstance(v, (np.floating, np.integer)):
                det[k] = float(v)
            elif isinstance(v, (list, tuple)):
                det[k] = [_to_float(x) for x in v]
        det.setdefault("conf",    0.0)
        det.setdefault("label",   "unknown")
        det.setdefault("source",  "unknown")
        det.setdefault("box",     [])
        out.append(det)
    return out


def _encode_bgr(img_bgr) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode()


def _classifier_dict(cls_result) -> dict:
    diag = {}
    for k, v in (cls_result.diagnostics or {}).items():
        diag[k] = _to_float(v) if isinstance(v, (np.floating, np.integer)) else v
    return {
        "view":               cls_result.view,
        "groundedness_score": float(cls_result.groundedness_score),
        "sky_score":          float(cls_result.sky_score),
        "horizon_score":      float(cls_result.horizon_score),
        "texture_score":      float(cls_result.texture_score),
        "diagnostics":        diag,
    }


def _effective_view(tmp_path: str, model_override: str) -> str:
    """Return 'aerial' or 'ground' — either forced by override or from classifier."""
    if model_override in ("aerial",):
        return "aerial"
    if model_override in ("orion", "ground", "coco"):
        return "ground"
    return classify(tmp_path).view


def _run_inference(tmp_path: str, conf_aerial: float, conf_ground: float,
                   conf_coco: float, run_coco: bool,
                   model_override: str = "auto", tel: Optional[CameraTelemetry] = None) -> dict:
    """Classify → detect → dedup → annotate.  Respects model_override."""
    cls_result = classify(tmp_path)

    # If override forced a view, patch the classifier result view for downstream
    if model_override in ("aerial",):
        cls_result.view = "aerial"
    elif model_override in ("orion", "ground", "coco"):
        cls_result.view = "ground"

    # Build predict kwargs
    kwargs = dict(
        view=cls_result.view,
        conf_aerial=conf_aerial,
        conf_ground=conf_ground,
        conf_coco=conf_coco,
        run_coco=run_coco,
    )
    # If a specific sub-model was requested, we still use the normal predict()
    # but force the view so only that branch runs.  "coco" forces ground with
    # run_coco=True; you can extend this by editing model_registry if needed.
    if model_override == "coco":
        kwargs["run_coco"] = True

    det_result = predict(tmp_path, **kwargs)

    if cls_result.view == "ground":
        det_result["detections"] = deduplicate_ground(det_result["detections"])

    orig_bgr = cv2.imread(tmp_path)
    h, w = orig_bgr.shape[:2]

    # Elevate bounding boxes to geospatial coordinates before drawing
    if tel and det_result.get("detections"):
        tel.frame_w = w
        tel.frame_h = h
        aspect = h / w
        import math
        hfov_r = math.radians(tel.hfov_deg)
        tel.vfov_deg = math.degrees(2 * math.atan(math.tan(hfov_r / 2) * aspect))
        enrich_detections_with_geo(det_result["detections"], tel)

    annotated = annotate_image(
        orig_bgr,
        det_result["detections"],
        view=cls_result.view,
        classifier_result=cls_result,
    )
    return _make_serializable({
        "classifier":      _classifier_dict(cls_result),
        "threat_analysis": analyze_threat(det_result["detections"], cls_result.view),
        "detections":      _clean_detections(det_result["detections"]),
        "counts":          count_summary(det_result["detections"]),
        "original_image":  _encode_bgr(orig_bgr),
        "annotated_image": _encode_bgr(annotated),
        "model_used":      model_override,
        "image_w":         w,
        "image_h":         h,
    })


# ── video helpers ──────────────────────────────────────────────────────────

def _load_ultralytics_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


def _draw_tracks_obb(frame, results):
    """Draw OBB boxes + track IDs on frame."""
    annotated = frame.copy()
    if not results or results[0].obb is None:
        return annotated

    obb = results[0].obb
    if obb.xywhr is None:
        return annotated

    names = results[0].names
    # obb.data shape: (N, 7) → cx,cy,w,h,angle,conf,cls
    for i, box in enumerate(obb.xywhr):
        cx, cy, w, h, angle = float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])
        conf = float(obb.conf[i])
        cls  = int(obb.cls[i])
        tid  = int(obb.id[i]) if obb.id is not None else -1
        label_text = f"{names.get(cls, cls)} #{tid} {conf:.2f}"

        # get 4 corner points
        rect = ((cx, cy), (w, h), np.degrees(angle))
        pts  = cv2.boxPoints(rect).astype(np.int32)
        cv2.polylines(annotated, [pts], True, (0, 220, 80), 1)
        cv2.putText(annotated, label_text, (pts[0][0], pts[0][1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 80), 1)
    return annotated


def _draw_tracks_bbox(frame, results, color=(0, 150, 255)):
    """Draw regular BBOX + track IDs on frame."""
    annotated = frame.copy()
    if not results or results[0].boxes is None:
        return annotated

    boxes = results[0].boxes
    names = results[0].names
    for i, box in enumerate(boxes.xyxy):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        conf = float(boxes.conf[i])
        cls  = int(boxes.cls[i])
        tid  = int(boxes.id[i]) if boxes.id is not None else -1
        label_text = f"{names.get(cls, cls)} #{tid} {conf:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
        cv2.putText(annotated, label_text, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return annotated


def _draw_stored_obb(frame, dets, merge_map, names, hud_text):
    """Second-pass OBB draw: uses stored detection dicts + canonical ID remapping."""
    annotated = frame.copy()
    for d in dets:
        cx, cy, w, h, angle = d["box"]
        conf = d["conf"]
        cls  = d["cls"]
        tid  = merge_map.get(d["tid"], d["tid"])
        label_text = f"{names.get(cls, cls)} #{tid} {conf:.2f}"
        rect = ((cx, cy), (w, h), np.degrees(angle))
        pts  = cv2.boxPoints(rect).astype(np.int32)
        cv2.polylines(annotated, [pts], True, (0, 220, 80), 1)
        cv2.putText(annotated, label_text, (pts[0][0], pts[0][1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 80), 1)
    if hud_text:
        cv2.putText(annotated, hud_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    return annotated


def _draw_stored_bbox(frame, dets, merge_map, names, hud_text, color=(0, 150, 255)):
    """Second-pass BBOX draw: uses stored detection dicts + canonical ID remapping."""
    annotated = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        conf = d["conf"]
        cls  = d["cls"]
        tid  = merge_map.get(d["tid"], d["tid"])
        label_text = f"{names.get(cls, cls)} #{tid} {conf:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
        cv2.putText(annotated, label_text, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    if hud_text:
        cv2.putText(annotated, hud_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    return annotated


def _process_video(
    video_path: str,
    model_override: str,
    conf_aerial: float,
    conf_ground: float,
    conf_coco: float,
    run_coco: bool,
    tracker: str,
    max_frames: int,
    output_path: str,
    reid_enabled: bool  = False,
    reid_sim_thresh: float = 0.70,
) -> dict:
    """Frame-by-frame tracking pipeline. Returns stats dict."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video file")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ── classify from first frame ──────────────────────────────────────────
    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError("Empty video")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)    # rewind

    if model_override == "auto":
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tmp_frame_path = tf.name
        cv2.imwrite(tmp_frame_path, first_frame)
        try:
            cls_result = classify(tmp_frame_path)
        finally:
            try:
                os.unlink(tmp_frame_path)
            except Exception:
                pass
        view = cls_result.view
        cls_info = _classifier_dict(cls_result)
    elif model_override == "aerial":
        view = "aerial"
        cls_info = {"view": "aerial", "groundedness_score": 0.0,
                    "sky_score": 0.0, "horizon_score": 0.0, "texture_score": 0.0, "diagnostics": {}}
    else:
        view = "ground"
        cls_info = {"view": "ground", "groundedness_score": 1.0,
                    "sky_score": 0.0, "horizon_score": 0.0, "texture_score": 0.0, "diagnostics": {}}

    # ── pick model ─────────────────────────────────────────────────────────
    if model_override == "aerial" or (model_override == "auto" and view == "aerial"):
        model_path = str(AERIAL_MODEL_PATH)
        is_obb     = True
        conf       = conf_aerial
    elif model_override == "coco":
        model_path = str(COCO_MODEL_PATH)
        is_obb     = False
        conf       = conf_coco
    else:  # orion / ground / auto-ground
        model_path = str(GROUND_MODEL_PATH)
        is_obb     = False
        conf       = conf_ground

    model = YOLO(model_path)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    _TRACKER_CFGS = {
        "bytetrack":    str(WORKSPACE / "config" / "trackers" / "bytetrack.yaml"),
        "botsort":      str(WORKSPACE / "config" / "trackers" / "botsort.yaml"),
        "botsort_reid": str(WORKSPACE / "config" / "trackers" / "botsort_reid.yaml"),
    }
    tracker_cfg = _TRACKER_CFGS.get(tracker, "bytetrack.yaml")

    track_counts: dict = {}
    unique_ids:   set  = set()
    total_dets         = 0
    frame_idx          = 0
    reid_model   = load_osnet(device="cuda") if reid_enabled else None
    reid_gallery = FeatureGallery(gallery_size=8)
    frame_dets: list   = []   # per-frame stored detection dicts for second pass
    all_store:  list   = []   # all detections across all frames, for post-processing
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ── PASS 1: tracking + gallery build (no rendering yet) ───────────────
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and frame_idx >= max_frames:
            break

        results = model.track(
            frame, conf=conf, persist=True,
            tracker=tracker_cfg, verbose=False,
            device=0,
        )

        per_frame: list = []
        if results:
            r0 = results[0]
            if is_obb and r0.obb is not None:
                obb = r0.obb
                if obb.cls is not None and len(obb.cls):
                    for i, cls_id in enumerate(obb.cls):
                        tid  = int(obb.id[i]) if obb.id is not None else -1
                        name = model.names.get(int(cls_id), str(int(cls_id)))
                        track_counts[name] = track_counts.get(name, 0) + 1
                        total_dets += 1
                        unique_ids.add(tid)
                        rec = {
                            "box":  obb.xywhr[i].cpu().numpy().tolist(),
                            "conf": float(obb.conf[i]),
                            "cls":  int(cls_id),
                            "tid":  tid,
                            "label": name, # Add label for threat analysis
                            "source": "dota-obb",
                        }
                        per_frame.append(rec)
                        all_store.append(rec) # Store for later analysis
                        if reid_enabled and reid_model is not None and tid >= 0:
                            crop = extract_crop(frame, obb.xywhr[i], is_obb=True)
                            if crop is not None:
                                reid_gallery.update(tid, embed(reid_model, crop))
            elif not is_obb and r0.boxes is not None:
                boxes = r0.boxes
                if boxes.cls is not None and len(boxes.cls):
                    for i, cls_id in enumerate(boxes.cls):
                        tid  = int(boxes.id[i]) if boxes.id is not None else -1
                        name = model.names.get(int(cls_id), str(int(cls_id)))
                        track_counts[name] = track_counts.get(name, 0) + 1
                        total_dets += 1
                        unique_ids.add(tid)
                        rec = {
                            "box":  boxes.xyxy[i].cpu().numpy().tolist(),
                            "conf": float(boxes.conf[i]),
                            "cls":  int(cls_id),
                            "tid":  tid,
                            "label": name, # Add label for threat analysis
                            "source": "coco" if model_override == "coco" else "orion",
                        }
                        per_frame.append(rec)
                        all_store.append(rec) # Store for later analysis
                        if reid_enabled and reid_model is not None and tid >= 0:
                            crop = extract_crop(frame, boxes.xyxy[i], is_obb=False)
                            if crop is not None:
                                reid_gallery.update(tid, embed(reid_model, crop))

        frame_dets.append(per_frame)
        frame_idx += 1

    cap.release()

    # ── compute merge map ─────────────────────────────────────────────────
    reid_merges = 0
    merge_map_: dict = {}
    if reid_enabled:
        merge_map_   = merge_fragmented_ids(reid_gallery, sim_thresh=reid_sim_thresh)
        reid_merges  = len(merge_map_)
        unique_ids, track_counts = apply_merge_map(merge_map_, unique_ids, track_counts)
        print(f"[ReID] {reid_merges} ID(s) merged: {merge_map_}")

    # Apply merge map and construct unique detections for threat analysis
    unique_tracks_store = {}
    untracked_store = []
    for det in all_store:
        if reid_enabled and merge_map_:
            det["tid"] = merge_map_.get(det["tid"], det["tid"])
        tid = det["tid"]
        if tid == -1:
            untracked_store.append(det)
        else:
            if tid not in unique_tracks_store or det["conf"] > unique_tracks_store[tid]["conf"]:
                unique_tracks_store[tid] = det
                
    unique_detections = list(unique_tracks_store.values()) + untracked_store
    
    # Deduplicate ground detections across the entire video if view is ground (e.g. non-moving cars)
    if view == "ground":
        unique_detections = deduplicate_ground(unique_detections)
    
    # Rebuild track counts from the final deduplicated unique items
    final_track_counts = {}
    for det in unique_detections:
        name = det["label"]
        final_track_counts[name] = final_track_counts.get(name, 0) + 1

    # ── threat analysis over entire video ─────────────────────────────────────
    # We pass the final unique tracks to ThreatAnalyzer
    threat_analysis = analyze_threat(unique_detections, view)

    # ── PASS 2: re-render video with canonical IDs ────────────────────────
    cap2   = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for fi, per_frame in enumerate(frame_dets):
        ok2, frame2 = cap2.read()
        if not ok2:
            break
        hud = f"FRAME {fi+1}  VIEW:{view.upper()}  MODEL:{Path(model_path).name}"
        if reid_enabled and merge_map_:
            hud += f"  ReID:{reid_merges}merge"
        if is_obb:
            out = _draw_stored_obb(frame2, per_frame, merge_map_, model.names, hud)
        else:
            out = _draw_stored_bbox(frame2, per_frame, merge_map_, model.names, hud)
        writer.write(out)
    cap2.release()
    writer.release()

    return _make_serializable({
        "view":             view,
        "classifier":       cls_info,
        "model_used":       model_override,
        "model_path":       Path(model_path).name,
        "total_frames":     int(frame_idx),
        "source_frames":    int(total),
        "fps":              fps,
        "unique_tracks":    len(unique_detections),
        "total_detections": int(total_dets),
        "track_counts":     final_track_counts,
        "reid_merges":      int(reid_merges),
        "threat_analysis":  threat_analysis,
    })


# ──────────────────────────────────────────────────────────────────────────
# routes
# ──────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    return {"models": MODELS_CATALOGUE}


@app.post("/predict")
async def predict_single(
    file:           UploadFile = File(...),
    conf_aerial:    float      = Form(0.25),
    conf_ground:    float      = Form(0.25),
    conf_coco:      float      = Form(0.20),
    run_coco:       bool       = Form(True),
    model_override: str        = Form("auto"),
):
    suffix = Path(file.filename).suffix or ".jpg"
    data   = await file.read()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        result = _run_inference(
            tmp_path, conf_aerial, conf_ground, conf_coco, run_coco, model_override
        )
        result["filename"] = file.filename
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        os.unlink(tmp_path)


@app.post("/predict/batch")
async def predict_batch(
    files:          list[UploadFile] = File(...),
    conf_aerial:    float            = Form(0.25),
    conf_ground:    float            = Form(0.25),
    conf_coco:      float            = Form(0.20),
    run_coco:       bool             = Form(True),
    model_override: str              = Form("auto"),
):
    results = []
    for file in files:
        suffix = Path(file.filename).suffix or ".jpg"
        data   = await file.read()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            r = _run_inference(
                tmp_path, conf_aerial, conf_ground, conf_coco, run_coco, model_override
            )
            r["filename"] = file.filename
            r["error"]    = None
            results.append(r)
        except Exception as exc:
            results.append({"filename": file.filename, "error": str(exc)})
        finally:
            os.unlink(tmp_path)

    return {"results": results}


@app.post("/predict/video")
async def predict_video(
    file:            UploadFile = File(...),
    conf_aerial:     float      = Form(0.25),
    conf_ground:     float      = Form(0.25),
    conf_coco:       float      = Form(0.20),
    run_coco:        bool       = Form(True),
    model_override:  str        = Form("auto"),
    tracker:         str        = Form("bytetrack"),
    max_frames:      int        = Form(0),
    reid_enabled:    bool       = Form(False),
    reid_sim_thresh: float      = Form(0.70),
):
    suffix = Path(file.filename).suffix or ".mp4"
    data   = await file.read()

    # save input to temp
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    # unique output path
    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = str(VIDEO_DIR / out_name)

    # cap frames for CPU — 0 means user explicitly wants all frames
    effective_max = max_frames if max_frames > 0 else 300

    try:
        loop = asyncio.get_event_loop()
        fn = partial(
            _process_video,
            video_path=tmp_path,
            model_override=model_override,
            conf_aerial=conf_aerial,
            conf_ground=conf_ground,
            conf_coco=conf_coco,
            run_coco=run_coco,
            tracker=tracker,
            max_frames=effective_max,
            output_path=out_path,
            reid_enabled=reid_enabled,
            reid_sim_thresh=reid_sim_thresh,
        )
        stats = await loop.run_in_executor(None, fn)
        stats["filename"]    = file.filename
        stats["video_id"]    = out_name
        stats["video_url"]   = f"/video/{out_name}"
        return stats
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}\n\n{tb}")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.get("/video/{filename}")
def get_video(filename: str):
    path = VIDEO_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(path), media_type="video/mp4")


# ──────────────────────────────────────────────────────────────────────────
# Realtime streaming endpoints
# ──────────────────────────────────────────────────────────────────────────

@app.post("/stream/upload")
async def stream_upload(file: UploadFile = File(...)):
    """Save uploaded video and return a stream_id for the WebSocket session."""
    suffix = Path(file.filename).suffix or ".mp4"
    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    stream_id = uuid.uuid4().hex
    _stream_store[stream_id] = tmp_path
    return {"stream_id": stream_id}


@app.websocket("/ws/stream/{stream_id}")
async def stream_video(
    websocket: WebSocket,
    stream_id: str,
):
    """
    WebSocket endpoint for realtime frame-by-frame streaming.
    Client sends one JSON message with params, server pushes annotated frames.
    Messages sent by server:
      {"type":"frame","idx":N,"total":M,"image":"<b64>","counts":{...},"fps":F}
      {"type":"done","stats":{...}}
      {"type":"error","detail":"..."}
    """
    await websocket.accept()

    tmp_path = _stream_store.get(stream_id)
    if not tmp_path or not os.path.exists(tmp_path):
        await websocket.send_json({"type": "error", "detail": "stream_id not found"})
        await websocket.close()
        return

    try:
        # receive params from client
        params = await websocket.receive_json()
        model_override = params.get("model_override", "auto")
        conf_aerial    = float(params.get("conf_aerial", 0.25))
        conf_ground    = float(params.get("conf_ground", 0.25))
        conf_coco      = float(params.get("conf_coco", 0.20))
        tracker         = params.get("tracker", "bytetrack")
        max_frames      = int(params.get("max_frames", 0))
        reid_enabled    = bool(params.get("reid_enabled", False))
        reid_sim_thresh = float(params.get("reid_sim_thresh", 0.70))

        from ultralytics import YOLO

        cap   = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if not cap.isOpened() or total == 0:
            await websocket.send_json({"type": "error", "detail": "Cannot open video"})
            await websocket.close()
            return

        # classify view from first frame
        ok, first_frame = cap.read()
        if not ok:
            await websocket.send_json({"type": "error", "detail": "Empty video"})
            await websocket.close()
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if model_override == "auto":
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                tf_path = tf.name
            cv2.imwrite(tf_path, first_frame)
            try:
                cls_result = classify(tf_path)
                view = cls_result.view
            finally:
                try: os.unlink(tf_path)
                except: pass
        elif model_override == "aerial":
            view = "aerial"
        else:
            view = "ground"

        # pick model + conf
        if model_override == "aerial" or (model_override == "auto" and view == "aerial"):
            model_path = str(AERIAL_MODEL_PATH)
            is_obb     = True
            conf       = conf_aerial
        elif model_override == "coco":
            model_path = str(COCO_MODEL_PATH)
            is_obb     = False
            conf       = conf_coco
        else:
            model_path = str(GROUND_MODEL_PATH)
            is_obb     = False
            conf       = conf_ground

        model = YOLO(model_path)
        _WS_TRACKER_CFGS = {
            "bytetrack":    str(WORKSPACE / "config" / "trackers" / "bytetrack.yaml"),
            "botsort":      str(WORKSPACE / "config" / "trackers" / "botsort.yaml"),
            "botsort_reid": str(WORKSPACE / "config" / "trackers" / "botsort_reid.yaml"),
        }
        tracker_cfg = _WS_TRACKER_CFGS.get(tracker, "bytetrack.yaml")

        frame_idx    = 0
        track_counts: dict = {}
        unique_ids:   set  = set()
        total_dets   = 0
        ws_reid_model   = load_osnet(device="cuda") if reid_enabled else None
        ws_reid_gallery = FeatureGallery(gallery_size=8)
        effective_max = max_frames if max_frames > 0 else 0

        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            if effective_max and frame_idx >= effective_max:
                break

            results = model.track(
                frame, conf=conf, persist=True,
                tracker=tracker_cfg, verbose=False,
                device=0,
            )

            # accumulate counts
            if results:
                r0 = results[0]
                if is_obb and r0.obb is not None:
                    obb = r0.obb
                    if obb.cls is not None and len(obb.cls):
                        for cls_id in obb.cls:
                            name = model.names.get(int(cls_id), str(int(cls_id)))
                            track_counts[name] = track_counts.get(name, 0) + 1
                            total_dets += 1
                    if obb.id is not None and len(obb.id):
                        for tid in obb.id: unique_ids.add(int(tid))
                elif not is_obb and r0.boxes is not None:
                    boxes = r0.boxes
                    if boxes.cls is not None and len(boxes.cls):
                        for cls_id in boxes.cls:
                            name = model.names.get(int(cls_id), str(int(cls_id)))
                            track_counts[name] = track_counts.get(name, 0) + 1
                            total_dets += 1
                    if boxes.id is not None and len(boxes.id):
                        for tid in boxes.id: unique_ids.add(int(tid))

            # ── Re-ID gallery update ─────────────────────────────────────
            if reid_enabled and ws_reid_model is not None:
                r0 = results[0]
                if is_obb and r0.obb is not None:
                    obb = r0.obb
                    if obb.id is not None and obb.xywhr is not None:
                        for i, tid in enumerate(obb.id):
                            crop = extract_crop(frame, obb.xywhr[i], is_obb=True)
                            if crop is not None:
                                emb = embed(ws_reid_model, crop)
                                ws_reid_gallery.update(int(tid), emb)
                elif not is_obb and r0.boxes is not None:
                    boxes = r0.boxes
                    if boxes.id is not None and boxes.xyxy is not None:
                        for i, tid in enumerate(boxes.id):
                            crop = extract_crop(frame, boxes.xyxy[i], is_obb=False)
                            if crop is not None:
                                emb = embed(ws_reid_model, crop)
                                ws_reid_gallery.update(int(tid), emb)

            # draw annotations
            if is_obb:
                annotated = _draw_tracks_obb(frame, results)
            else:
                annotated = _draw_tracks_bbox(frame, results)

            # HUD overlay
            cv2.putText(annotated,
                f"FRAME {frame_idx+1}/{total}  VIEW:{view.upper()}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            # encode frame to JPEG bytes → base64
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buf).decode()

            proc_fps = round(1.0 / max(time.time() - t0, 1e-6), 1)

            await websocket.send_json({
                "type":   "frame",
                "idx":    frame_idx,
                "total":  total,
                "image":  b64,
                "counts": {k: int(v) for k, v in track_counts.items()},
                "fps":    proc_fps,
            })
            frame_idx += 1

            # yield control so WebSocket can flush
            await asyncio.sleep(0)

        cap.release()

        # ── Post-hoc Re-ID merge ─────────────────────────────────────────
        ws_reid_merges = 0
        if reid_enabled:
            merge_map      = merge_fragmented_ids(ws_reid_gallery, sim_thresh=reid_sim_thresh)
            ws_reid_merges = len(merge_map)
            unique_ids, track_counts = apply_merge_map(merge_map, unique_ids, track_counts)

        await websocket.send_json({
            "type":  "done",
            "stats": _make_serializable({
                "view":             view,
                "model_path":       Path(model_path).name,
                "total_frames":     int(frame_idx),
                "unique_tracks":    int(len(unique_ids)),
                "total_detections": int(total_dets),
                "track_counts":     {k: int(v) for k, v in track_counts.items()},
                "reid_merges":      int(ws_reid_merges),
            }),
        })

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb)
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass
    finally:
        # cleanup temp file
        tp = _stream_store.pop(stream_id, None)
        if tp:
            try: os.unlink(tp)
            except: pass
        try: await websocket.close()
        except: pass


# ──────────────────────────────────────────────────────────────────────────
# Geolocation — Telemetry endpoint
# ──────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel  # noqa: E402 (already available via fastapi dep)


class TelemetryIn(BaseModel):
    lat: float
    lon: float
    alt_m: float = 300.0
    hfov_deg: float = 60.0
    vfov_deg: Optional[float] = None
    frame_w: int = 1920
    frame_h: int = 1080
    pitch_deg: float = -90.0   # -90 = nadir (straight down)
    yaw_deg: float = 0.0
    roll_deg: float = 0.0


@app.post("/telemetry")
def set_telemetry(body: TelemetryIn):
    """Store platform telemetry used for geolocation of future /predict calls."""
    _active_telemetry.clear()
    _active_telemetry.update(body.model_dump())
    return {"status": "ok", "telemetry": _active_telemetry}


@app.get("/telemetry")
def get_telemetry_status():
    """Return current telemetry config or null if not set."""
    return {"telemetry": _active_telemetry or None}


# ──────────────────────────────────────────────────────────────────────────
# Zone management endpoints
# ──────────────────────────────────────────────────────────────────────────

class ZoneIn(BaseModel):
    id: str
    name: str
    polygon: list                 # [[x,y], ...] pixel-space or GPS coords
    type: str = "loiter"         # "loiter" | "breach"
    dwell_seconds: float = 10.0
    severity: str = "MEDIUM"     # LOW | MEDIUM | HIGH | CRITICAL
    color_bgr: list = [0, 50, 255]
    active: bool = True


@app.get("/zones")
def list_zones():
    """Return all configured surveillance zones."""
    return {"zones": _zone_manager.list_zones()}


@app.post("/zones")
def create_zone(body: ZoneIn):
    """Create or replace a surveillance zone."""
    zone = _zone_manager.add_zone(body.model_dump())
    return {"status": "created", "zone_id": zone.id}


@app.delete("/zones/{zone_id}")
def delete_zone(zone_id: str):
    """Remove a surveillance zone by ID."""
    removed = _zone_manager.remove_zone(zone_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"status": "deleted", "zone_id": zone_id}


@app.put("/zones/{zone_id}")
def update_zone(zone_id: str, body: ZoneIn):
    """Update an existing zone."""
    updated = _zone_manager.update_zone(zone_id, body.model_dump())
    if updated is None:
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"status": "updated", "zone_id": zone_id}


# ──────────────────────────────────────────────────────────────────────────
# Alerts
# ──────────────────────────────────────────────────────────────────────────

@app.get("/alerts")
def get_alerts(
    limit: int = 50,
    severity: Optional[str] = None,
    zone_id: Optional[str] = None,
):
    """
    Return recent zone alerts.
    Optional filters: ?severity=HIGH  ?zone_id=gate_north  ?limit=100
    """
    filtered = _alert_store
    if severity:
        filtered = [a for a in filtered if a["severity"] == severity.upper()]
    if zone_id:
        filtered = [a for a in filtered if a["zone_id"] == zone_id]
    return {"alerts": filtered[-limit:]}


@app.delete("/alerts")
def clear_alerts():
    """Clear all stored alerts."""
    _alert_store.clear()
    return {"status": "cleared"}


# ──────────────────────────────────────────────────────────────────────────
# Image prediction with geolocation
# ──────────────────────────────────────────────────────────────────────────

@app.post("/predict/geo")
async def predict_with_geo(
    file:           UploadFile = File(...),
    conf_aerial:    float      = Form(0.25),
    conf_ground:    float      = Form(0.25),
    conf_coco:      float      = Form(0.20),
    run_coco:       bool       = Form(True),
    model_override: str        = Form("auto"),
):
    """
    Same as /predict but also:
    - Enriches detections with (lat, lon) if telemetry is configured
    - Evaluates zones and returns any zone alerts triggered
    """
    suffix = Path(file.filename).suffix or ".jpg"
    data   = await file.read()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        # Pass telemetry to inference so the bounding boxes are elevated and drawn in cyan
        tel = _get_telemetry()
        result = _run_inference(
            tmp_path, conf_aerial, conf_ground, conf_coco, run_coco, model_override, tel=tel
        )
        result["filename"] = file.filename
        result["telemetry_active"] = bool(tel and result.get("detections"))

        # Zone evaluation
        frame_h = tel.frame_h if tel else result.get("image_h", 1080)
        frame_w = tel.frame_w if tel else result.get("image_w", 1920)
        zone_alerts_raw = _zone_manager.process_frame(
            result["detections"], fps=1.0
        )
        zone_alerts = [a.to_dict() for a in zone_alerts_raw]
        result["zone_alerts"] = zone_alerts

        # Persist alerts
        _alert_store.extend(zone_alerts)
        if len(_alert_store) > _MAX_ALERTS:
            del _alert_store[:-_MAX_ALERTS]

        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        os.unlink(tmp_path)
