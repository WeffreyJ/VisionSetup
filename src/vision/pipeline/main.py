from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import cv2
import numpy as np

from vision.detector.yolo import PersonDetector
from vision.events.engine import EventEngine
from vision.events.writer import append_jsonl, save_thumbnail
from vision.models import Event, Track, Zone
from vision.posture.mock import MockPosture
from vision.tracker.core import IoUTracker
from vision.utils import draw
from vision.utils.geometry import denormalize_points, normalize_points
from vision.video.capture import open_source, read_frame
from vision.zones.store import load_zones, save_zones


class PipelineState:
    def __init__(self) -> None:
        self.drawing: bool = False
        self.current_points: List[tuple[int, int]] = []
        self.hud: bool = True


def run_pipeline(
    cfg: dict,
    headless: bool = False,
    detector: Optional[PersonDetector] = None,
    tracker: Optional[IoUTracker] = None,
) -> None:
    video_cfg = cfg.get("video", {})
    source = video_cfg.get("source", "0")
    width = int(video_cfg.get("width", 640))
    height = int(video_cfg.get("height", 480))
    max_frames = int(video_cfg.get("max_frames", 0)) or None

    model_cfg = cfg.get("model", {})
    tracker_cfg = cfg.get("tracker", {})
    posture_cfg = cfg.get("posture", {"enabled": False})
    rules_cfg = cfg.get("rules", {})
    io_cfg = cfg.get("io", {})
    ui_cfg = cfg.get("ui", {})

    alerts_path = Path(io_cfg.get("alerts_jsonl", "logs/alerts.jsonl"))
    thumbs_dir = Path(io_cfg.get("thumbs_dir", "media/thumbs"))
    zones_path = io_cfg.get("zones_path", "configs/zones.json")

    zones = load_zones(zones_path)
    if not zones:
        zones = [Zone(name="ZoneA", points=[[0.2, 0.7], [0.8, 0.7], [0.8, 0.95], [0.2, 0.95]])]

    cap = open_source(source, width, height)
    if detector is None:
        detector = PersonDetector(
            weights=model_cfg.get("weights", "yolo11n.pt"),
            imgsz=model_cfg.get("imgsz", 640),
            conf=model_cfg.get("conf", 0.25),
            iou=model_cfg.get("iou", 0.45),
            device=model_cfg.get("device", "cpu"),
        )
    tracker = tracker or IoUTracker(
        iou_thresh=tracker_cfg.get("iou_thresh", 0.2),
        max_lost=tracker_cfg.get("max_lost", 30),
    )
    posture = MockPosture() if posture_cfg.get("enabled", True) else None
    posture_period = posture_cfg.get("period_frames", 5)

    event_engine = EventEngine(cooldown_s=rules_cfg.get("cooldown_s", 5))
    last_events: Deque[Event] = deque(maxlen=10)
    state = PipelineState()

    if not headless:
        cv2.namedWindow("VISION", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("VISION", width, height)

        def on_mouse(event, x, y, _flags, _param):
            if not state.drawing:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                state.current_points.append((x, y))

        cv2.setMouseCallback("VISION", on_mouse)

    frame_count = 0
    last_ts = time.time()
    fps = 0.0
    while True:
        frame = read_frame(cap)
        if frame is None:
            break
        frame_count += 1

        detections = detector.infer(frame)
        tracks = tracker.update(detections)
        now_ts = time.time()
        if posture:
            posture.update(frame, tracks, now_ts, posture_period)

        zones_px = {z.name: denormalize_points(z.points, frame.shape[1], frame.shape[0]) for z in zones}
        events = event_engine.update(zones_px, tracks)
        for ev in events:
            if ev.type == "entry":
                if tracks:
                    for track in tracks:
                        if track.track_id == ev.track_id:
                            ev.thumb = save_thumbnail(frame, track.bbox, thumbs_dir)
                            break
            append_jsonl(alerts_path, ev)
            last_events.append(ev)

        counts = draw.draw_tracks(frame, tracks, zones_px)
        if state.drawing and state.current_points:
            pts = np.array(state.current_points, dtype=np.int32)
            cv2.polylines(frame, [pts], False, (255, 255, 255), 2)
        draw.draw_zones(frame, zones_px)
        if state.hud:
            draw.draw_hud(frame, fps, last_events, counts, ui_cfg.get("font_scale_factor", 0.0015))

        if not headless:
            cv2.imshow("VISION", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("z"):
                state.drawing = not state.drawing
                state.current_points.clear()
            if key == ord("c"):
                state.current_points.clear()
            if key == ord("h"):
                state.hud = not state.hud
            if key == ord("s") and len(state.current_points) >= 3:
                name = f"Zone{len(zones)+1}"
                norm = normalize_points(state.current_points, frame.shape[1], frame.shape[0])
                zones.append(Zone(name=name, points=norm))
                save_zones(zones_path, zones)
                state.current_points.clear()
        if max_frames and frame_count >= max_frames:
            break
        if frame_count % 15 == 0:
            now = time.time()
            fps = 15 / (now - last_ts + 1e-6)
            last_ts = now

    cap.release()
    if not headless:
        cv2.destroyAllWindows()
