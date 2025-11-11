from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from vision.models import Track


class Posture(ABC):
    @abstractmethod
    def update(self, frame, tracks: List[Track], now_ts: float, period_frames: int) -> None:
        """Mutate track.posture when update is due."""
