import json
from pathlib import Path

import numpy as np

from vision.models import Track
from vision.pipeline.main import run_pipeline


class FakeDetector:
    def infer(self, frame):
        return [{"bbox": (50, 50, 100, 160), "score": 0.9, "cls": "person"}]


class FakeTracker:
    def __init__(self):
        self.frames = [self._track((80, 120)), self._track((80, 120)), self._track((200, 200))]
        self.idx = 0

    def _track(self, centroid):
        return Track(
            track_id=1,
            cls="person",
            bbox=(centroid[0] - 10, centroid[1] - 30, centroid[0] + 10, centroid[1] + 30),
            score=0.9,
            centroid=centroid,
            posture="standing",
        )

    def update(self, dets):
        idx = min(self.idx, len(self.frames) - 1)
        self.idx += 1
        return [self.frames[idx]]


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames

    def read(self):
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        return True, frame

    def release(self):
        pass


def test_pipeline_headless(tmp_path, sample_config, monkeypatch):
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(3)]
    fake_cap = FakeCapture(frames)

    def fake_open(src, width, height):
        return fake_cap

    def fake_read(cap):
        ok, frame = cap.read()
        return frame if ok else None

    monkeypatch.setattr("vision.video.capture.open_source", fake_open)
    monkeypatch.setattr("vision.video.capture.read_frame", fake_read)

    cfg = sample_config
    cfg["video"]["max_frames"] = 3
    run_pipeline(cfg, headless=True, detector=FakeDetector(), tracker=FakeTracker())
    alert_file = Path(cfg["io"]["alerts_jsonl"])
    assert alert_file.exists()
    data = [json.loads(line) for line in alert_file.read_text().splitlines() if line]
    entry = next(ev for ev in data if ev["type"] == "entry")
    if thumb := entry.get("thumb"):
        assert Path(thumb).exists()
