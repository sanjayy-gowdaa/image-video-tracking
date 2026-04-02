"""
geo_utils.py — Target Geolocation for Military ISR Pipeline
============================================================
Converts pixel-space bounding box centroids → WGS-84 GPS coordinates
using a pinhole camera model + platform telemetry (drone/sensor).

Usage
-----
    from geo_utils import CameraTelemetry, pixel_to_gps, GeoAnnotator

    tel = CameraTelemetry(
        lat=28.6139, lon=77.2090,          # platform position (degrees)
        alt_m=500.0,                        # altitude above ground (metres)
        pitch_deg=-30.0,                    # nose-down positive
        yaw_deg=45.0,                       # compass heading (0=N, 90=E)
        roll_deg=0.0,
        hfov_deg=60.0,                      # horizontal field-of-view
        vfov_deg=45.0,                      # vertical field-of-view
        frame_w=1920,
        frame_h=1080,
    )

    lat, lon = pixel_to_gps(cx=960, cy=540, telemetry=tel)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

# ── Earth constants ────────────────────────────────────────────────────────
_R_EARTH = 6_371_000.0  # mean radius in metres


@dataclass
class CameraTelemetry:
    """All external sensor inputs needed for geolocation.

    Required fields
    ---------------
    lat, lon    : platform GPS position in decimal degrees
    alt_m       : height above ground level (metres)
    hfov_deg    : horizontal field-of-view (degrees)
    frame_w     : frame width in pixels
    frame_h     : frame height in pixels

    Optional fields (default = nadir/straight-down)
    ---------------
    pitch_deg   : camera pitch relative to horizon (negative = nose-down)
    yaw_deg     : compass heading that the camera bore-sight points toward
    roll_deg    : camera roll (positive = clockwise when viewed from behind)
    vfov_deg    : vertical fov; computed from hfov + aspect ratio if None
    """

    lat: float
    lon: float
    alt_m: float
    hfov_deg: float
    frame_w: int
    frame_h: int
    pitch_deg: float = -90.0          # nadir (straight down) by default
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    vfov_deg: Optional[float] = None  # auto-computed if None

    def __post_init__(self):
        if self.vfov_deg is None:
            aspect = self.frame_h / self.frame_w
            hfov_r = math.radians(self.hfov_deg)
            self.vfov_deg = math.degrees(2 * math.atan(math.tan(hfov_r / 2) * aspect))


# ── core math ─────────────────────────────────────────────────────────────

def _rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Build a 3×3 rotation matrix (ZYX: yaw → pitch → roll)."""
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    r = math.radians(roll_deg)

    Ry = np.array([[ math.cos(p), 0, math.sin(p)],
                   [           0, 1,           0],
                   [-math.sin(p), 0, math.cos(p)]])

    Rx = np.array([[1,           0,            0],
                   [0, math.cos(r), -math.sin(r)],
                   [0, math.sin(r),  math.cos(r)]])

    Rz = np.array([[ math.cos(y), -math.sin(y), 0],
                   [ math.sin(y),  math.cos(y), 0],
                   [           0,            0, 1]])

    # Base camera looks down Z-axis. Rotate by Pitch (Y constraint), Roll (X constraint), Yaw (Z constraint)
    return Rz @ Ry @ Rx


def _offset_to_latlon(
    origin_lat: float, origin_lon: float,
    dx_m: float, dy_m: float,
) -> Tuple[float, float]:
    """Translate (dx, dy) metres relative to origin → (lat, lon)."""
    lat_offset = dy_m / _R_EARTH
    lon_offset = dx_m / (_R_EARTH * math.cos(math.radians(origin_lat)))
    return (
        origin_lat + math.degrees(lat_offset),
        origin_lon + math.degrees(lon_offset),
    )


def pixel_to_gps(
    cx: float,
    cy: float,
    telemetry: CameraTelemetry,
) -> Tuple[float, float]:
    """
    Project a pixel centroid (cx, cy) to (latitude, longitude).

    Parameters
    ----------
    cx, cy     : pixel coordinates of the detection centroid
    telemetry  : CameraTelemetry instance

    Returns
    -------
    (lat, lon) in decimal degrees — (nan, nan) if ray doesn't hit ground
    """
    tel = telemetry

    # ── pixel → normalised image coordinates ──────────────────────────────
    # NDC: centre = (0,0), corners = (±1, ±1)
    nx = (cx - tel.frame_w / 2.0) / (tel.frame_w / 2.0)
    ny = (cy - tel.frame_h / 2.0) / (tel.frame_h / 2.0)

    # ── NDC → angular offsets from bore-sight ──────────────────────────────
    alpha_x = nx * (tel.hfov_deg / 2.0)   # horizontal angle offset
    alpha_y = ny * (tel.vfov_deg / 2.0)   # vertical angle offset

    # ── Build ray direction in camera frame (forward = +Z) ───────────────
    ray_cam = np.array([
        math.tan(math.radians(alpha_x)),
        math.tan(math.radians(alpha_y)),
        1.0,
    ])
    ray_cam /= np.linalg.norm(ray_cam)

    # ── Rotate to world ENU frame ─────────────────────────────────────────
    R = _rotation_matrix(tel.pitch_deg, tel.yaw_deg, tel.roll_deg)
    ray_world = R @ ray_cam   # [East, North, Up]

    # ── Intersect ray with ground plane (z=0) ─────────────────────────────
    # Camera at height alt_m.  Ray: P = [0,0,alt] + t*ray_world
    # Ground: z = 0 → t = -alt_m / ray_world[2]
    if abs(ray_world[2]) < 1e-6 or ray_world[2] > 0:
        # Ray is horizontal or pointing up — no ground intersection
        return (float("nan"), float("nan"))

    t = -tel.alt_m / ray_world[2]
    dx_m = ray_world[0] * t   # East offset  (metres)
    dy_m = ray_world[1] * t   # North offset (metres)

    return _offset_to_latlon(tel.lat, tel.lon, dx_m, dy_m)


def bbox_centroid(box: list) -> Tuple[float, float]:
    """Return (cx, cy) for multiple box formats:
    - [x1, y1, x2, y2]               → AABB, use midpoint
    - [[x,y], [x,y], [x,y], [x,y]]   → OBB polygon corners, use mean
    - [cx, cy, w, h, angle]           → OBB xywhr, use first two values
    """
    if not box:
        return (0.0, 0.0)

    # OBB polygon corners: list of [x,y] pairs
    if isinstance(box[0], (list, tuple)):
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    if len(box) == 4:
        # AABB: [x1, y1, x2, y2]
        x1, y1, x2, y2 = (float(v) for v in box)
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    # OBB xywhr: [cx, cy, w, h, angle]
    return (float(box[0]), float(box[1]))


# ── Annotator helper ───────────────────────────────────────────────────────

class GeoAnnotator:
    """
    Draws GPS coordinates on top of a frame for each detection.

    Parameters
    ----------
    telemetry : CameraTelemetry
    font_scale : OpenCV font scale
    color : BGR tuple
    """

    def __init__(
        self,
        telemetry: CameraTelemetry,
        font_scale: float = 0.4,
        color: Tuple[int, int, int] = (0, 255, 200),
    ):
        self.tel = telemetry
        self.font_scale = font_scale
        self.color = color

    def annotate(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """Return a copy of frame with GPS coordinates overlaid."""
        out = frame.copy()
        for det in detections:
            box = det.get("box", [])
            if not box:
                continue
            cx, cy = bbox_centroid(box)
            lat, lon = pixel_to_gps(cx, cy, self.tel)
            if math.isnan(lat):
                continue
            label = f"({lat:.5f}, {lon:.5f})"
            x, y = int(cx), int(cy)
            cv2.putText(
                out, label, (x, y - 18),
                cv2.FONT_HERSHEY_SIMPLEX, self.font_scale,
                self.color, 1, cv2.LINE_AA,
            )
        return out


def enrich_detections_with_geo(
    detections: list,
    telemetry: CameraTelemetry,
) -> list:
    """
    Add 'lat' and 'lon' keys to each detection dict in-place.

    Parameters
    ----------
    detections : list of detection dicts (must have 'box' key)
    telemetry  : CameraTelemetry instance

    Returns
    -------
    Same list, mutated.
    """
    for det in detections:
        box = det.get("box", [])
        if box:
            cx, cy = bbox_centroid(box)
            lat, lon = pixel_to_gps(cx, cy, telemetry)
            det["lat"] = round(lat, 6) if not math.isnan(lat) else None
            det["lon"] = round(lon, 6) if not math.isnan(lon) else None
        else:
            det["lat"] = None
            det["lon"] = None
    return detections
