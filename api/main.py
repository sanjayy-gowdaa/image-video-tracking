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
    deduplicate_ground, annotate_image, count_summary,
)

# ── video output dir ───────────────────────────────────────────────────────
VIDEO_DIR = WORKSPACE / "video_results"
VIDEO_DIR.mkdir(exist_ok=True)

# ── in-memory store for stream upload session ──────────────────────────────
_stream_store: dict = {}   # stream_id -> tmp_path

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
                   model_override: str = "auto") -> dict:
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

    annotated = annotate_image(
        tmp_path,
        det_result["detections"],
        view=cls_result.view,
        classifier_result=cls_result,
    )

    orig_bgr = cv2.imread(tmp_path)
    return _make_serializable({
        "classifier":      _classifier_dict(cls_result),
        "detections":      _clean_detections(det_result["detections"]),
        "counts":          count_summary(det_result["detections"]),
        "original_image":  _encode_bgr(orig_bgr),
        "annotated_image": _encode_bgr(annotated),
        "model_used":      model_override,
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
        cv2.polylines(annotated, [pts], True, (0, 220, 80), 2)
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
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label_text, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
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

    # ── writer ─────────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    tracker_cfg = "bytetrack.yaml" if tracker == "bytetrack" else "botsort.yaml"

    track_counts: dict  = {}
    unique_ids:   set   = set()
    total_dets          = 0
    frame_idx           = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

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

        # count detections — OBB models use .obb, regular models use .boxes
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
                    for tid in obb.id:
                        unique_ids.add(int(tid))
            elif not is_obb and r0.boxes is not None:
                boxes = r0.boxes
                if boxes.cls is not None and len(boxes.cls):
                    for cls_id in boxes.cls:
                        name = model.names.get(int(cls_id), str(int(cls_id)))
                        track_counts[name] = track_counts.get(name, 0) + 1
                        total_dets += 1
                if boxes.id is not None and len(boxes.id):
                    for tid in boxes.id:
                        unique_ids.add(int(tid))

        # annotate frame
        if is_obb:
            annotated_frame = _draw_tracks_obb(frame, results)
        else:
            annotated_frame = _draw_tracks_bbox(frame, results)

        # overlay HUD info
        cv2.putText(annotated_frame,
                    f"FRAME {frame_idx+1}  VIEW:{view.upper()}  MODEL:{Path(model_path).name}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        writer.write(annotated_frame)
        frame_idx += 1

    cap.release()
    writer.release()

    return _make_serializable({
        "view":             view,
        "classifier":       cls_info,
        "model_used":       model_override,
        "model_path":       Path(model_path).name,
        "total_frames":     int(frame_idx),
        "source_frames":    int(total),
        "fps":              float(fps),
        "unique_tracks":    int(len(unique_ids)),
        "total_detections": int(total_dets),
        "track_counts":     {k: int(v) for k, v in track_counts.items()},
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
    file:           UploadFile = File(...),
    conf_aerial:    float      = Form(0.25),
    conf_ground:    float      = Form(0.25),
    conf_coco:      float      = Form(0.20),
    run_coco:       bool       = Form(True),
    model_override: str        = Form("auto"),
    tracker:        str        = Form("bytetrack"),
    max_frames:     int        = Form(0),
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
        tracker        = params.get("tracker", "bytetrack")
        max_frames     = int(params.get("max_frames", 0))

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

        model       = YOLO(model_path)
        tracker_cfg = "bytetrack.yaml" if tracker == "bytetrack" else "botsort.yaml"

        frame_idx    = 0
        track_counts: dict = {}
        unique_ids:   set  = set()
        total_dets   = 0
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

        await websocket.send_json({
            "type":  "done",
            "stats": _make_serializable({
                "view":             view,
                "model_path":       Path(model_path).name,
                "total_frames":     int(frame_idx),
                "unique_tracks":    int(len(unique_ids)),
                "total_detections": int(total_dets),
                "track_counts":     {k: int(v) for k, v in track_counts.items()},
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

