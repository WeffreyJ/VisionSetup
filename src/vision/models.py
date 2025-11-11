from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

Pt = Tuple[float, float]
BBox = Tuple[int, int, int, int]


@dataclass
class Zone:
    name: str
    points: List[Pt]


@dataclass
class Track:
    track_id: int
    cls: str
    bbox: BBox
    score: float
    centroid: Tuple[int, int]
    posture: str = "unknown"
    last_pose_ts: float = 0.0
    last_seen_ts: float = 0.0


@dataclass
class Event:
    type: str
    ts: str
    zone: str
    track_id: int
    posture: str
    count_in_zone: int
    centroid: Tuple[int, int]
    thumb: Optional[str] = None


Config = Dict[str, Any]
