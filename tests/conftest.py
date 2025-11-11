import json
from pathlib import Path

import pytest

from vision.models import Zone
from vision.zones.store import save_zones


@pytest.fixture
def sample_config(tmp_path):
    cfg = {
        "video": {"source": str(tmp_path / "video.mp4"), "width": 320, "height": 240, "max_frames": 10},
        "model": {"weights": "yolo11n.pt", "imgsz": 640, "conf": 0.25, "iou": 0.45, "device": "cpu"},
        "tracker": {"iou_thresh": 0.2, "max_lost": 3},
        "posture": {"enabled": False},
        "rules": {"cooldown_s": 0.1},
        "io": {
            "alerts_jsonl": str(tmp_path / "alerts.jsonl"),
            "thumbs_dir": str(tmp_path / "thumbs"),
            "zones_path": str(tmp_path / "zones.json"),
        },
        "ui": {"font_scale_factor": 0.0015},
    }
    save_zones(cfg["io"]["zones_path"], [Zone(name="A", points=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]])])
    return cfg
