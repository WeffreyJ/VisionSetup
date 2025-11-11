from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

from vision.models import Track
from vision.utils.geometry import bbox_centroid


@dataclass
class TrackedObject:
    bbox: tuple[int, int, int, int]
    cls: str
    score: float
    track_id: int
    lost: int = 0
    last_seen_ts: float = field(default_factory=time.time)
    posture: str = "unknown"
    last_pose_ts: float = 0.0


class IoUTracker:
    def __init__(self, iou_thresh: float = 0.2, max_lost: int = 30) -> None:
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.next_id = 1
        self.tracks: Dict[int, TrackedObject] = {}

    def update(self, dets: List[dict]) -> List[Track]:
        now = time.time()
        for trk in self.tracks.values():
            trk.lost += 1
        assigned: set[int] = set()
        for det in dets:
            bbox = det["bbox"]
            best_id = None
            best_iou = 0.0
            for tid, trk in self.tracks.items():
                iou_val = self._iou(bbox, trk.bbox)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_id = tid
            if best_id is not None and best_iou >= self.iou_thresh and best_id not in assigned:
                trk = self.tracks[best_id]
                trk.bbox = bbox
                trk.score = det.get("score", trk.score)
                trk.cls = det.get("cls", trk.cls)
                trk.lost = 0
                trk.last_seen_ts = now
                assigned.add(best_id)
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = TrackedObject(
                    bbox=bbox,
                    cls=det.get("cls", "person"),
                    score=det.get("score", 0.0),
                    track_id=tid,
                )
                assigned.add(tid)
        to_delete = [tid for tid, trk in self.tracks.items() if trk.lost > self.max_lost]
        for tid in to_delete:
            del self.tracks[tid]
        tracks: List[Track] = []
        for trk in self.tracks.values():
            centroid = bbox_centroid(trk.bbox)
            tracks.append(
                Track(
                    track_id=trk.track_id,
                    cls=trk.cls,
                    bbox=trk.bbox,
                    score=trk.score,
                    centroid=centroid,
                    posture=trk.posture,
                    last_pose_ts=trk.last_pose_ts,
                    last_seen_ts=trk.last_seen_ts,
                )
            )
        return tracks

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        area_a = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
        area_b = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
        denom = area_a + area_b - inter + 1e-9
        return inter / denom
