from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover - ultralytics optional for tests
    YOLO = None  # type: ignore


class PersonDetector:
    def __init__(self, weights: str, imgsz: int, conf: float, iou: float, device: str) -> None:
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLO not installed")
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"Weights not found: {weights}")
        self.model = YOLO(str(path))
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device

    def infer(self, frame: np.ndarray) -> List[Dict]:
        results = self.model(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device)
        dets: List[Dict] = []
        if not results:
            return dets
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), score, cls in zip(xyxy, scores, classes):
            if int(cls) != 0:
                continue
            dets.append({
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "score": float(score),
                "cls": "person",
            })
        return dets
