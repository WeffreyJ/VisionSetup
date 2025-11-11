from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def open_source(source: str | int, width: int, height: int) -> cv2.VideoCapture:
    src = source
    if isinstance(source, str) and source.isdigit():
        src = int(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok:
        return None
    return frame
