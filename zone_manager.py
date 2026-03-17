"""
zone_manager.py — Zone-Based Alerting for Military ISR Pipeline
===============================================================
Defines surveillance zones as pixel-space or GPS polygons and fires
alerts when tracked targets:
  1. Cross a tripwire / perimeter (BREACH event)
  2. Linger inside a zone past a dwell-time threshold (LOITERING event)

Zones are persisted as JSON in config/zones.json so they survive
server restarts and can be edited without redeploying.

Quick start
-----------
    from zone_manager import ZoneManager

    zm = ZoneManager()

    # Define a no-go zone as pixel polygon
    zm.add_zone({
        "id": "gate_north",
        "name": "North Gate",
        "type": "loiter",           # "loiter" | "breach"
        "polygon": [[100,50],[400,50],[400,300],[100,300]],
        "dwell_seconds": 10.0,
        "severity": "HIGH",
    })

    # Per frame: feed detections
    alerts = zm.process_frame(detections=frame_dets, fps=25.0)
    for alert in alerts:
        print(alert)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────
_WORKSPACE = Path(__file__).resolve().parent
_ZONES_PATH = _WORKSPACE / "config" / "zones.json"
_ZONES_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── data models ────────────────────────────────────────────────────────────

@dataclass
class Zone:
    id: str
    name: str
    polygon: List[List[float]]          # [[x,y], ...] pixel coords (≥3 points)
    zone_type: str = "loiter"           # "loiter" | "breach"
    dwell_seconds: float = 10.0         # only for loiter zones
    severity: str = "MEDIUM"           # LOW | MEDIUM | HIGH | CRITICAL
    color_bgr: Tuple[int, int, int] = (0, 50, 255)   # overlay colour
    active: bool = True

    @property
    def np_polygon(self) -> np.ndarray:
        return np.array(self.polygon, dtype=np.float32)


@dataclass
class ZoneAlert:
    zone_id: str
    zone_name: str
    zone_type: str          # "loiter" | "breach"
    track_id: int
    label: str
    severity: str
    timestamp: float = field(default_factory=time.time)
    dwell_seconds: Optional[float] = None   # populated for loiter events
    entry_point: Optional[List[float]] = None   # [x,y] where breach occurred
    lat: Optional[float] = None
    lon: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "zone_id":       self.zone_id,
            "zone_name":     self.zone_name,
            "zone_type":     self.zone_type,
            "track_id":      self.track_id,
            "label":         self.label,
            "severity":      self.severity,
            "timestamp":     self.timestamp,
            "dwell_seconds": self.dwell_seconds,
            "entry_point":   self.entry_point,
            "lat":           self.lat,
            "lon":           self.lon,
        }


# ── geometry helpers ────────────────────────────────────────────────────────

def _point_in_polygon(px: float, py: float, polygon: np.ndarray) -> bool:
    """OpenCV-based point-in-polygon test."""
    if len(polygon) < 3:
        return False
    pts = polygon.reshape((-1, 1, 2)).astype(np.float32)
    result = cv2.pointPolygonTest(pts, (float(px), float(py)), False)
    return result >= 0


def _centroid_from_det(det: dict) -> Optional[Tuple[float, float]]:
    box = det.get("box", [])
    if not box:
        return None
    if len(box) == 4:
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    # OBB [cx,cy,w,h,angle]
    return (float(box[0]), float(box[1]))


# ── manager ────────────────────────────────────────────────────────────────

class ZoneManager:
    """
    Manages surveillance zones, dwell timers, and alert generation.

    Thread safety: NOT thread-safe by default; wrap in a lock if called
    from multiple threads simultaneously.
    """

    def __init__(self, zones_path: Path = _ZONES_PATH):
        self._path = zones_path
        self._zones: Dict[str, Zone] = {}

        # Dwell tracking: {(zone_id, track_id): entry_time_seconds}
        self._dwell_timers: Dict[Tuple[str, int], float] = {}
        # Already-alerted loiter targets this session (avoid spam)
        self._loiter_alerted: set = set()
        # Breach tracking: tracks that already triggered a breach alert
        self._breach_alerted: set = set()

        self._load()

    # ── persistence ───────────────────────────────────────────────────────

    def _load(self):
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                for z in raw:
                    self._zones[z["id"]] = Zone(
                        id=z["id"],
                        name=z.get("name", z["id"]),
                        polygon=z["polygon"],
                        zone_type=z.get("type", "loiter"),
                        dwell_seconds=float(z.get("dwell_seconds", 10.0)),
                        severity=z.get("severity", "MEDIUM"),
                        color_bgr=tuple(z.get("color_bgr", [0, 50, 255])),
                        active=z.get("active", True),
                    )
            except Exception as exc:
                print(f"[ZoneManager] Failed to load zones: {exc}")

    def _save(self):
        data = []
        for z in self._zones.values():
            data.append({
                "id":            z.id,
                "name":          z.name,
                "polygon":       z.polygon,
                "type":          z.zone_type,
                "dwell_seconds": z.dwell_seconds,
                "severity":      z.severity,
                "color_bgr":     list(z.color_bgr),
                "active":        z.active,
            })
        self._path.write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )

    # ── CRUD ──────────────────────────────────────────────────────────────

    def add_zone(self, zone_dict: dict) -> Zone:
        z = Zone(
            id=zone_dict["id"],
            name=zone_dict.get("name", zone_dict["id"]),
            polygon=zone_dict["polygon"],
            zone_type=zone_dict.get("type", "loiter"),
            dwell_seconds=float(zone_dict.get("dwell_seconds", 10.0)),
            severity=zone_dict.get("severity", "MEDIUM"),
            color_bgr=tuple(zone_dict.get("color_bgr", [0, 50, 255])),
            active=zone_dict.get("active", True),
        )
        self._zones[z.id] = z
        self._save()
        return z

    def remove_zone(self, zone_id: str) -> bool:
        if zone_id in self._zones:
            del self._zones[zone_id]
            self._save()
            # clean dwell timers for removed zone
            to_del = [k for k in self._dwell_timers if k[0] == zone_id]
            for k in to_del:
                del self._dwell_timers[k]
            return True
        return False

    def list_zones(self) -> List[dict]:
        return [
            {
                "id":            z.id,
                "name":          z.name,
                "polygon":       z.polygon,
                "type":          z.zone_type,
                "dwell_seconds": z.dwell_seconds,
                "severity":      z.severity,
                "color_bgr":     list(z.color_bgr),
                "active":        z.active,
            }
            for z in self._zones.values()
        ]

    def update_zone(self, zone_id: str, zone_dict: dict) -> Optional[Zone]:
        if zone_id not in self._zones:
            return None
        zone_dict["id"] = zone_id
        return self.add_zone(zone_dict)

    # ── core logic ────────────────────────────────────────────────────────

    def process_frame(
        self,
        detections: List[dict],
        fps: float = 25.0,
        frame_time: Optional[float] = None,
    ) -> List[ZoneAlert]:
        """
        Evaluate all active zones against the current frame's detections.

        Parameters
        ----------
        detections  : list of detection dicts (must have 'box', 'tid', 'label')
        fps         : used to compute elapsed real time if frame_time is None
        frame_time  : wall-clock time of this frame (time.time()); uses now() if None

        Returns
        -------
        List of ZoneAlert objects fired this frame.
        """
        now = frame_time if frame_time is not None else time.time()
        alerts: List[ZoneAlert] = []

        active_zones = [z for z in self._zones.values() if z.active]
        if not active_zones:
            return alerts

        for det in detections:
            centroid = _centroid_from_det(det)
            if centroid is None:
                continue
            cx, cy = centroid
            tid = int(det.get("tid", -1))
            label = det.get("label", "unknown")
            lat = det.get("lat")
            lon = det.get("lon")

            for zone in active_zones:
                inside = _point_in_polygon(cx, cy, zone.np_polygon)
                key = (zone.id, tid)

                if zone.zone_type == "breach":
                    # ── Tripwire / perimeter breach ───────────────────────
                    alert_key = (zone.id, tid, "breach")
                    if inside and alert_key not in self._breach_alerted:
                        self._breach_alerted.add(alert_key)
                        alerts.append(ZoneAlert(
                            zone_id=zone.id,
                            zone_name=zone.name,
                            zone_type="breach",
                            track_id=tid,
                            label=label,
                            severity=zone.severity,
                            timestamp=now,
                            entry_point=[cx, cy],
                            lat=lat,
                            lon=lon,
                        ))
                    elif not inside and alert_key in self._breach_alerted:
                        # Target left: reset so re-entry fires again
                        self._breach_alerted.discard(alert_key)

                else:
                    # ── Loitering ─────────────────────────────────────────
                    alert_key = (zone.id, tid, "loiter")
                    if inside:
                        if key not in self._dwell_timers:
                            # First frame inside — start timer
                            self._dwell_timers[key] = now
                        else:
                            dwell = now - self._dwell_timers[key]
                            if (dwell >= zone.dwell_seconds
                                    and alert_key not in self._loiter_alerted):
                                self._loiter_alerted.add(alert_key)
                                alerts.append(ZoneAlert(
                                    zone_id=zone.id,
                                    zone_name=zone.name,
                                    zone_type="loiter",
                                    track_id=tid,
                                    label=label,
                                    severity=zone.severity,
                                    timestamp=now,
                                    dwell_seconds=round(dwell, 1),
                                    lat=lat,
                                    lon=lon,
                                ))
                    else:
                        # Target left zone — reset timer and loiter alert
                        self._dwell_timers.pop(key, None)
                        self._loiter_alerted.discard(alert_key)

        return alerts

    # ── overlay renderer ──────────────────────────────────────────────────

    def draw_zones(
        self,
        frame: np.ndarray,
        active_alerts: Optional[List[ZoneAlert]] = None,
    ) -> np.ndarray:
        """
        Overlay zone polygons and alert labels on a frame.

        Parameters
        ----------
        frame          : BGR numpy array
        active_alerts  : if provided, zones with active alerts will flash red

        Returns
        -------
        Annotated copy of the frame.
        """
        out = frame.copy()
        alert_zone_ids = {a.zone_id for a in (active_alerts or [])}
        overlay = out.copy()

        for zone in self._zones.values():
            if not zone.active:
                continue
            pts = np.array(zone.polygon, dtype=np.int32).reshape((-1, 1, 2))
            color = (0, 0, 220) if zone.id in alert_zone_ids else zone.color_bgr
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(out, [pts], True, color, 2)
            # Zone label
            cx_label = int(np.mean([p[0] for p in zone.polygon]))
            cy_label = int(np.mean([p[1] for p in zone.polygon]))
            cv2.putText(
                out, f"[{zone.severity}] {zone.name}",
                (cx_label - 40, cy_label),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
            )

        # Blend translucent fill
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)

        # Alert ticker at top-right
        if active_alerts:
            for i, alert in enumerate(active_alerts[:5]):
                msg = f"ALERT: {alert.zone_name} | TID={alert.track_id} | {alert.zone_type.upper()}"
                cv2.putText(
                    out, msg,
                    (10, 50 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA,
                )

        return out

    # ── session reset ─────────────────────────────────────────────────────

    def reset_session(self):
        """Clear in-memory dwell timers and alert history (call between videos)."""
        self._dwell_timers.clear()
        self._loiter_alerted.clear()
        self._breach_alerted.clear()
