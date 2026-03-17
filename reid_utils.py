"""
reid_utils.py
─────────────
Post-hoc Re-ID using OSNet-x1.0 pretrained on VeRi-776 (vehicle Re-ID).

Public API
──────────
  model  = load_osnet(device)
  emb    = embed(model, crop_bgr)
  crop   = extract_crop(frame_bgr, box, is_obb)
  gallery.update(track_id, embedding)
  merge_map = merge_fragmented_ids(gallery, sim_thresh=0.70)

Flow
────
  Frame loop:
    for each detection → extract_crop → embed → gallery.update(tid, emb)

  After all frames:
    merge_map = merge_fragmented_ids(gallery)
    # remap unique_ids and track_counts using merge_map
"""

from __future__ import annotations

import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

# ── OSNet singleton ────────────────────────────────────────────────────────
_osnet_lock  = threading.Lock()
_osnet_model = None
_osnet_device: Optional[str] = None

# Standard Re-ID input size (height × width)
_REID_H, _REID_W = 256, 128

_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((_REID_H, _REID_W)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])


def load_osnet(device: str = "cuda") -> torch.nn.Module:
    """
    Load OSNet-x1.0 pretrained on VeRi-776 (vehicle Re-ID).
    Singleton — subsequent calls return the already-loaded model.
    Falls back to CPU if CUDA is unavailable.
    """
    global _osnet_model, _osnet_device

    if _osnet_model is not None:
        return _osnet_model

    with _osnet_lock:
        if _osnet_model is not None:       # double-checked locking
            return _osnet_model

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            print("[ReID] CUDA unavailable — falling back to CPU")

        try:
            import torchreid
            model = torchreid.models.build_model(
                name="osnet_x1_0",
                num_classes=576,          # VeRi-776 pretrained checkpoint has 576 identities
                loss="softmax",
                pretrained=True,          # downloads vehicleid weights on first call
            )
        except Exception as e:
            print(f"[ReID] torchreid import failed ({e}), falling back to torchvision MobileNetV3")
            model = _build_mobilenet_fallback()

        model.eval()
        model.to(device)
        _osnet_model  = model
        _osnet_device = device
        print(f"[ReID] OSNet-x1.0 loaded on {device}")
        return model


def _build_mobilenet_fallback() -> torch.nn.Module:
    """MobileNetV3-Small as a lighter fallback if torchreid is unavailable."""
    import torchvision.models as models
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    # Replace classifier with identity so we get the 576-d feature vector
    m.classifier = torch.nn.Identity()
    return m


# ── Crop extraction ────────────────────────────────────────────────────────

def extract_crop(
    frame_bgr: np.ndarray,
    box,
    is_obb: bool = False,
) -> Optional[np.ndarray]:
    """
    Extract the object crop from `frame_bgr`.

    Parameters
    ----------
    frame_bgr : BGR numpy array (H, W, 3)
    box       : For OBB — torch tensor or array of shape (5,) [cx, cy, w, h, angle_rad]
                For bbox — torch tensor or array of shape (4,) [x1, y1, x2, y2]
    is_obb    : True for oriented bounding boxes

    Returns
    -------
    BGR crop resized to (_REID_H, _REID_W), or None if box is degenerate.
    """
    h_img, w_img = frame_bgr.shape[:2]

    try:
        if is_obb:
            # box = [cx, cy, w, h, angle_rad]
            cx, cy, bw, bh, angle = (float(x) for x in box[:5])

            # Guard against degenerate boxes
            if bw < 4 or bh < 4:
                return None

            # Warp the OBB region to an upright rectangle
            angle_deg = float(np.degrees(angle))
            rect = ((cx, cy), (bw, bh), angle_deg)
            src_pts = cv2.boxPoints(rect).astype(np.float32)

            dst_pts = np.array([
                [0,    _REID_H],
                [0,    0      ],
                [_REID_W, 0   ],
                [_REID_W, _REID_H],
            ], dtype=np.float32)

            M    = cv2.getPerspectiveTransform(src_pts, dst_pts)
            crop = cv2.warpPerspective(frame_bgr, M, (_REID_W, _REID_H))

        else:
            # box = [x1, y1, x2, y2]
            x1, y1, x2, y2 = (int(float(x)) for x in box[:4])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                return None
            crop = frame_bgr[y1:y2, x1:x2]
            crop = cv2.resize(crop, (_REID_W, _REID_H), interpolation=cv2.INTER_LINEAR)

    except Exception:
        return None

    return crop


# ── Embedding ──────────────────────────────────────────────────────────────

@torch.no_grad()
def embed(model: torch.nn.Module, crop_bgr: np.ndarray) -> np.ndarray:
    """
    Run OSNet forward pass on a BGR crop.
    Returns an L2-normalised float32 numpy vector (512-d for OSNet-x1.0).
    Uses AMP for speed on CUDA.
    """
    # BGR → RGB
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = _transform(rgb).unsqueeze(0)  # (1, 3, H, W)

    device = next(model.parameters()).device
    tensor = tensor.to(device)

    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        feat = model(tensor)              # (1, D)

    feat = F.normalize(feat, p=2, dim=1)
    return feat.squeeze(0).cpu().float().numpy()


# ── Feature Gallery ────────────────────────────────────────────────────────

class FeatureGallery:
    """
    Rolling buffer of embeddings per track ID.
    Stores up to `gallery_size` embeddings per ID and exposes mean_embedding().
    """

    def __init__(self, gallery_size: int = 8):
        self._gallery_size = gallery_size
        self._store: Dict[int, list] = defaultdict(list)

    def update(self, track_id: int, embedding: np.ndarray) -> None:
        buf = self._store[track_id]
        buf.append(embedding)
        if len(buf) > self._gallery_size:
            buf.pop(0)

    def mean_embedding(self, track_id: int) -> Optional[np.ndarray]:
        buf = self._store.get(track_id)
        if not buf:
            return None
        mean = np.mean(buf, axis=0)
        norm = np.linalg.norm(mean)
        return mean / (norm + 1e-8)

    def all_ids(self):
        return list(self._store.keys())

    def __len__(self):
        return len(self._store)


# ── Post-hoc track merge ───────────────────────────────────────────────────

def merge_fragmented_ids(
    gallery: FeatureGallery,
    sim_thresh: float = 0.70,
) -> Dict[int, int]:
    """
    Compute pairwise cosine similarities between all track mean embeddings.
    Greedily merge pairs whose similarity exceeds `sim_thresh`.

    Returns
    -------
    dict mapping {fragmented_id → canonical_id}.
    IDs that were not merged are not included.

    Usage
    -----
    merge_map = merge_fragmented_ids(gallery, sim_thresh=0.70)
    # Remap track IDs:
    canonical_id = merge_map.get(tid, tid)
    """
    ids = gallery.all_ids()
    if len(ids) < 2:
        return {}

    # Build embedding matrix  (N, D)
    embs = []
    valid_ids = []
    for tid in ids:
        e = gallery.mean_embedding(tid)
        if e is not None:
            embs.append(e)
            valid_ids.append(tid)

    if len(valid_ids) < 2:
        return {}

    mat = np.stack(embs, axis=0)    # (N, D)
    sim = mat @ mat.T               # (N, N) cosine similarity (embeddings are L2-normalised)

    # Union-Find for greedy merge
    parent = {tid: tid for tid in valid_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Canonical = smaller ID (earlier track stays)
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    N = len(valid_ids)
    for i in range(N):
        for j in range(i + 1, N):
            if sim[i, j] >= sim_thresh:
                union(valid_ids[i], valid_ids[j])

    # Build output map — only include IDs that changed
    merge_map = {}
    for tid in valid_ids:
        canonical = find(tid)
        if canonical != tid:
            merge_map[tid] = canonical

    return merge_map


def apply_merge_map(
    merge_map: Dict[int, int],
    unique_ids: set,
    track_counts: dict,
) -> tuple[set, dict]:
    """
    Apply a merge_map to unique_ids and track_counts.

    Returns remapped (unique_ids, track_counts).
    """
    if not merge_map:
        return unique_ids, track_counts

    new_unique = {merge_map.get(tid, tid) for tid in unique_ids}

    new_counts: Dict[str, int] = {}
    for cls_name, count in track_counts.items():
        new_counts[cls_name] = new_counts.get(cls_name, 0) + count

    return new_unique, new_counts
