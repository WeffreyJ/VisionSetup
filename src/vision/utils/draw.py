from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

from vision.models import Event, Track

PointPx = Tuple[int, int]


def draw_zones(frame: np.ndarray, zones_px: Mapping[str, Sequence[PointPx]], active: str | None = None) -> None:
    for name, pts in zones_px.items():
        if len(pts) < 2:
            continue
        color = (0, 165, 255) if name != active else (0, 255, 255)
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], True, color, 2, cv2.LINE_AA)
        cv2.putText(frame, name, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_tracks(frame: np.ndarray, tracks: Iterable[Track], zones_px: Mapping[str, Sequence[PointPx]]) -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in zones_px}
    zone_names = list(zones_px.keys())
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        inside_zones: List[str] = []
        for name in zone_names:
            pts = zones_px[name]
            if len(pts) < 3:
                continue
            if cv2.pointPolygonTest(np.array(pts, dtype=np.float32), track.centroid, False) >= 0:
                inside_zones.append(name)
                counts[name] += 1
        color = (0, 255, 0) if inside_zones else (0, 128, 255)
        thickness = 3 if inside_zones else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = f"#{track.track_id} · {track.posture}"
        if inside_zones:
            label += " · " + ",".join(inside_zones)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return counts


def draw_hud(
    frame: np.ndarray,
    fps: float,
    events: Deque[Event],
    counts: Mapping[str, int],
    font_scale_factor: float,
):
    h = frame.shape[0]
    scale = max(0.4, h * font_scale_factor)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    y = 40
    for name, count in counts.items():
        cv2.putText(frame, f"{name}: {count}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1)
        y += int(20 * scale)
    for ev in list(events)[-3:]:
        text = f"{ev.ts} {ev.type.upper()} #{ev.track_id} {ev.zone}"
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 200, 0), 1)
        y += int(20 * scale)
