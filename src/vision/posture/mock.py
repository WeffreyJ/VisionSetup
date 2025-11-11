from __future__ import annotations

from typing import List

from vision.models import Track
from vision.posture.base import Posture


class MockPosture(Posture):
    def update(self, frame, tracks: List[Track], now_ts: float, period_frames: int) -> None:
        for track in tracks:
            if now_ts - track.last_pose_ts < period_frames / 30.0:
                continue
            x1, y1, x2, y2 = track.bbox
            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            ratio = height / width
            track.posture = "standing" if ratio > 1.2 else "unknown"
            track.last_pose_ts = now_ts
