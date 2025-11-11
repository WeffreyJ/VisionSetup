from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from vision.models import Event, Track


def append_jsonl(path: str | Path, event: Event) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event.__dict__) + "\n")


def save_thumbnail(frame: np.ndarray, bbox: Tuple[int, int, int, int], thumbs_dir: str | Path) -> str:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    pad = 10
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w - 1, x2 + pad)
    y2 = min(h - 1, y2 + pad)
    crop = frame[y1:y2, x1:x2]
    thumbs_path = Path(thumbs_dir)
    thumbs_path.mkdir(parents=True, exist_ok=True)
    filename = thumbs_path / f"thumb_{x1}_{y1}.jpg"
    cv2.imwrite(str(filename), crop)
    return str(filename)
