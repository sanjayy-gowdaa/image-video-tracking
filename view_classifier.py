"""
view_classifier.py
------------------
Aerial vs. ground-level image classifier.

PRIMARY  : EfficientNet-B0 CNN (view_classifier_cnn.pt) — if model file exists.
FALLBACK : Heuristic-based (sky + horizon + texture signals) — used when CNN
           model is not found yet.

The public API is identical regardless of which backend runs:
    result = classify("path/to/img.jpg")
    result.view          # "aerial" or "ground"
    result.groundedness_score   # 0.0–1.0

Three independent signals are fused into a single groundedness_score in [0, 1].
    0.0  = definitely aerial / top-down
    1.0  = definitely ground level

Score > 0.40  →  "ground"
Score ≤ 0.40  →  "aerial"

No ML model is used — only OpenCV and NumPy.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


# ─────────────────────────── tuneable thresholds ────────────────────────────

SKY_WEIGHT        = 0.40   # sky detection carries the most information
HORIZON_WEIGHT    = 0.30   # horizon line is a strong structural cue
TEXTURE_WEIGHT    = 0.30   # texture isotropy is a soft tiebreaker

GROUND_THRESHOLD  = 0.50   # score above this → "ground", at/below → "aerial"


@dataclass
class ClassificationResult:
    view: str                          # "aerial" or "ground"
    groundedness_score: float          # 0.0 = aerial  …  1.0 = ground
    sky_score: float                   # individual signal (0-1)
    horizon_score: float               # individual signal (0-1)
    texture_score: float               # individual signal (0-1)
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"View: {self.view.upper()}  "
            f"(score={self.groundedness_score:.3f} | "
            f"sky={self.sky_score:.3f}, horizon={self.horizon_score:.3f}, "
            f"texture={self.texture_score:.3f})"
        )


# ──────────────────────────── helper: load image ────────────────────────────

def _load(image: "str | Path | np.ndarray") -> np.ndarray:
    """Accept a file path or a pre-loaded BGR numpy array."""
    if isinstance(image, np.ndarray):
        return image
    img = cv2.imread(str(image))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image}")
    return img


def _resize_for_analysis(img: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


# ──────────────────────── Signal 1: sky detection ───────────────────────────

def _sky_score(img_bgr: np.ndarray) -> Tuple[float, dict]:
    """
    Fraction of pixels in the upper-fifth of the image that match:
      • sky-blue  : HSV H∈[95°,130°], S>60, V>100  (strict blue sky)
      • overcast  : HSV S<20, V>210, AND spatially contiguous  (true white sky)

    Aerial images (camera pointing straight down) contain almost no sky.
    Ground-level photos typically have sky in the top portion.
    Water/terrain reflections are excluded by raising saturation & value thresholds.

    Returns (score 0-1, diagnostics dict).
    """
    h, w = img_bgr.shape[:2]
    # Use top 20% only — sky is always at the very top; avoids water/terrain confusion
    top_band = img_bgr[:max(h // 5, 10), :]

    hsv = cv2.cvtColor(top_band, cv2.COLOR_BGR2HSV)

    # Strict blue sky (higher saturation requirement filters water glints)
    blue_mask = cv2.inRange(hsv, (95, 60, 100), (130, 255, 255))
    # Strict overcast: very low saturation AND very high brightness (pure white cloud)
    grey_mask = cv2.inRange(hsv, (0, 0, 210), (180, 20, 255))

    sky_pixels = cv2.bitwise_or(blue_mask, grey_mask)

    # Require minimum contiguous sky region (morphological opening removes specks)
    kernel     = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    sky_clean  = cv2.morphologyEx(sky_pixels, cv2.MORPH_OPEN, kernel)

    total = top_band.shape[0] * top_band.shape[1]
    ratio = float(np.count_nonzero(sky_clean)) / (total + 1e-6)

    # Mapping: sky ratio 8% → ~0.5 ; 20% → ~1.0
    score = float(np.clip(ratio / 0.20, 0.0, 1.0))

    diag = {"sky_ratio": ratio, "top_band_shape": top_band.shape}
    return score, diag


# ──────────────────── Signal 2: horizon line detection ──────────────────────

def _horizon_score(img_bgr: np.ndarray) -> Tuple[float, dict]:
    """
    Detects near-horizontal lines (±15°) appearing in the middle
    vertical band (rows 20%–80%) using Canny + HoughLinesP.

    A strong, continuous horizon line → ground-level view.
    Aerial imagery → no horizon line, score ≈ 0.

    Returns (score 0-1, diagnostics dict).
    """
    h, w = img_bgr.shape[:2]

    grey   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grey, (5, 5), 0)
    edges  = cv2.Canny(blurred, 30, 100)

    # Only look in the true middle band (35%-65%) — avoids ship wakes and
    # road/shoreline features at image edges that fool the aerial detector
    roi = edges.copy()
    roi[:int(h * 0.35), :] = 0
    roi[int(h * 0.65):, :] = 0

    lines = cv2.HoughLinesP(
        roi, rho=1, theta=np.pi / 180,
        threshold=60,                  # higher threshold = fewer spurious lines
        minLineLength=int(w * 0.25),   # at least 25% of width (true horizon is long)
        maxLineGap=int(w * 0.04),
    )

    total_h_length = 0
    found_lines    = []
    line_y_centers: list[float] = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1 + 1e-6)))
            # Near-horizontal: angle < 15° or > 165°
            if angle < 15 or angle > 165:
                length = np.hypot(x2 - x1, y2 - y1)
                total_h_length += length
                found_lines.append((x1, y1, x2, y2, angle))
                line_y_centers.append((y1 + y2) / 2.0)

    # ── True horizon coherence check ──────────────────────────────────────
    # A real sky-meets-ground horizon has ALL lines clustered at roughly the
    # SAME vertical position (low y-spread).  Aerial features like roads,
    # coastlines and ship wakes produce horizontal lines scattered across
    # many different y-positions (high y-spread → NOT a horizon).
    #
    # We penalise the score when the y-spread is large relative to image height.
    if len(line_y_centers) >= 2:
        y_std_normalised = float(np.std(line_y_centers)) / (h + 1e-6)
        # If spread > 10% of image height, lines are scattered → aerial artefact
        coherence = float(np.clip(1.0 - y_std_normalised / 0.10, 0.0, 1.0))
    else:
        coherence = 1.0 if len(line_y_centers) == 1 else 0.0

    # Length score (must span ≥ 30% width to matter at all)
    length_score = float(np.clip(total_h_length / (1.5 * w + 1e-6), 0.0, 1.0))
    score = length_score * coherence

    diag = {
        "total_h_line_px": total_h_length,
        "num_h_lines": len(found_lines),
        "coherence": coherence,
        "y_std_normalised": float(np.std(line_y_centers) / (h + 1e-6)) if line_y_centers else 0.0,
        "lines": found_lines[:10],   # keep first 10 for viz
    }
    return score, diag


# ──────────────── Signal 3: texture isotropy (Laplacian variance) ────────────

def _texture_score(img_bgr: np.ndarray) -> Tuple[float, dict]:
    """
    Measures TOP-vs-BOTTOM vertical texture asymmetry.

    Ground-level photos:  top half = smooth sky (low Laplacian variance)
                          bottom half = textured ground (high Laplacian variance)
                          → ratio = bottom_var / top_var  >>  1  →  high score

    Aerial photos:        both halves have similar edge density regardless of
                          content (roads, coastlines, buildings scattered everywhere)
                          → ratio ≈ 1  →  low score

    score = clip( (ratio - 1.2) / 6.0, 0, 1 )
        ratio = 1.2 → score ≈ 0  (aerial)
        ratio = 7.2 → score = 1  (strong ground: dense bottom, empty sky top)

    Returns (score 0-1, diagnostics dict).
    """
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap  = np.abs(cv2.Laplacian(grey, cv2.CV_64F))
    h    = lap.shape[0]

    top_var    = float(np.var(lap[:h // 2, :]))
    bottom_var = float(np.var(lap[h // 2:, :]))

    ratio = bottom_var / (top_var + 1e-6)
    score = float(np.clip((ratio - 1.2) / 6.0, 0.0, 1.0))

    diag = {
        "top_lap_var":      top_var,
        "bottom_lap_var":   bottom_var,
        "bottom_top_ratio": ratio,
    }
    return score, diag


# ──────────────────────── CNN classifier (primary) ──────────────────────────

_CNN_MODEL_PATH  = Path(__file__).parent / "view_classifier_cnn.pt"
_LABEL_MAP_PATH  = Path(__file__).parent / "view_clf_label_map.json"

_cnn_model       = None   # loaded lazily on first call
_cnn_label_map   = None

_CNN_TRANSFORM   = None   # built lazily to avoid torchvision import at module load


def _get_cnn_transform():
    global _CNN_TRANSFORM
    if _CNN_TRANSFORM is None:
        from torchvision import transforms as T
        _CNN_TRANSFORM = T.Compose([
            T.ToPILImage(),
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return _CNN_TRANSFORM


def _load_cnn():
    global _cnn_model, _cnn_label_map
    if _cnn_model is None:
        import torch, json
        _cnn_model = torch.jit.load(str(_CNN_MODEL_PATH))
        _cnn_model.eval()
        if _LABEL_MAP_PATH.exists():
            with open(_LABEL_MAP_PATH) as f:
                _cnn_label_map = json.load(f)   # {"0": "aerial", "1": "ground"}
        else:
            _cnn_label_map = {"0": "aerial", "1": "ground"}
    return _cnn_model, _cnn_label_map


def _classify_cnn(img_bgr: np.ndarray) -> ClassificationResult:
    """Run CNN and return a ClassificationResult."""
    import torch
    model, label_map = _load_cnn()
    device = next(model.parameters()).device

    # BGR → RGB for torchvision
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor  = _get_cnn_transform()(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)                     # (1, 2)
        probs  = torch.softmax(logits, dim=1)[0]   # (2,)

    ground_prob = float(probs[1].cpu())            # index 1 = "ground"
    aerial_prob = float(probs[0].cpu())
    view        = "ground" if ground_prob > 0.50 else "aerial"

    return ClassificationResult(
        view=view,
        groundedness_score=round(ground_prob, 4),
        sky_score=0.0,
        horizon_score=0.0,
        texture_score=0.0,
        diagnostics={
            "backend":      "cnn",
            "ground_prob":  round(ground_prob, 4),
            "aerial_prob":  round(aerial_prob, 4),
            "model_path":   str(_CNN_MODEL_PATH),
        },
    )


# ─────────────────────────── public interface ────────────────────────────────

def classify(
    image: "str | Path | np.ndarray",
    threshold: float = GROUND_THRESHOLD,
    max_side: int = 640,
) -> ClassificationResult:
    """
    Classify an image as "aerial" or "ground".

    Uses CNN (view_classifier_cnn.pt) when available — falls back to
    heuristics (sky + horizon + texture) if model file is not found.

    Parameters
    ----------
    image     : file path (str/Path) or BGR numpy array
    threshold : heuristic groundedness cutoff (CNN ignores this)
    max_side  : resize longer edge before heuristic analysis

    Returns
    -------
    ClassificationResult  (view, scores, diagnostics)
    """
    img = _load(image)

    # ── Try CNN first ──
    if _CNN_MODEL_PATH.exists():
        try:
            return _classify_cnn(img)
        except Exception as e:
            print(f"[view_classifier] CNN failed ({e}), falling back to heuristics.")

    # ── Heuristic fallback ──
    small = _resize_for_analysis(img, max_side)

    sky_s,  sky_diag  = _sky_score(small)
    hor_s,  hor_diag  = _horizon_score(small)
    tex_s,  tex_diag  = _texture_score(small)

    fused = (
        SKY_WEIGHT     * sky_s +
        HORIZON_WEIGHT * hor_s +
        TEXTURE_WEIGHT * tex_s
    )

    view = "ground" if fused > threshold else "aerial"

    return ClassificationResult(
        view=view,
        groundedness_score=round(fused, 4),
        sky_score=round(sky_s, 4),
        horizon_score=round(hor_s, 4),
        texture_score=round(tex_s, 4),
        diagnostics={
            "backend":        "heuristic",
            "sky": sky_diag,
            "horizon": hor_diag,
            "texture": tex_diag,
            "threshold_used": threshold,
        },
    )


# ─────────────── optional: visualise signals for debugging ───────────────────

def debug_visualise(
    image: "str | Path | np.ndarray",
    result: Optional[ClassificationResult] = None,
) -> np.ndarray:
    """
    Return a composite BGR image showing the three heuristic signals.
    Useful in notebooks:  plt.imshow(cv2.cvtColor(debug_visualise(path), cv2.COLOR_BGR2RGB))
    """
    import cv2

    img   = _load(image)
    small = _resize_for_analysis(img, 640)
    h, w  = small.shape[:2]

    if result is None:
        result = classify(small)

    # ── Panel 1: sky mask on upper third ──
    panel_sky = small.copy()
    hsv  = cv2.cvtColor(small[:h//3], cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (90, 40, 80), (135, 255, 255))
    grey_mask = cv2.inRange(hsv, (0, 0, 180), (180, 25, 255))
    sky_mask  = cv2.bitwise_or(blue_mask, grey_mask)
    panel_sky[:h//3][sky_mask > 0] = (0, 255, 128)   # highlight sky green
    cv2.putText(panel_sky, f"Sky: {result.sky_score:.2f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ── Panel 2: horizon lines overlay ──
    panel_hor = small.copy()
    lines_data = result.diagnostics.get("horizon", {}).get("lines", [])
    for x1, y1, x2, y2, _ in lines_data:
        cv2.line(panel_hor, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(panel_hor, f"Horiz: {result.horizon_score:.2f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ── Panel 3: Laplacian magnitude ──
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap  = cv2.Laplacian(grey, cv2.CV_64F)
    lap_norm = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    panel_tex = cv2.applyColorMap(lap_norm, cv2.COLORMAP_HOT)
    ratio_val = result.diagnostics.get("texture", {}).get("bottom_top_ratio", 0.0)
    cv2.putText(panel_tex, f"Bot/Top ratio: {ratio_val:.2f}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ── Assemble 2×2 grid ──
    label_img = np.zeros((h, w, 3), dtype=np.uint8)
    tag = f"{result.view.upper()}  score={result.groundedness_score:.3f}"
    cv2.putText(label_img, tag, (10, h // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if result.view == "aerial" else (0, 128, 255), 2)

    top    = np.hstack([small,     panel_sky])
    bottom = np.hstack([panel_hor, panel_tex])
    grid   = np.vstack([top, bottom])

    return grid


# ────────────────────────────── CLI entry point ──────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python view_classifier.py <image_path> [threshold]")
        sys.exit(1)

    path = sys.argv[1]
    thr  = float(sys.argv[2]) if len(sys.argv) > 2 else GROUND_THRESHOLD
    res  = classify(path, threshold=thr)
    print(res)
