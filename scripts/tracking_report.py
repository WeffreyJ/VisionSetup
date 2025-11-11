#!/usr/bin/env python3
import argparse
import html
import os
from datetime import datetime

import cv2

from vision.detector.yolo import YOLODetector
from vision.tracker.factory import make_tracker
from vision.tracker.hooks import reid_relink
from vision.reid.module import ReID
from vision.tracker.core import iou as bbox_iou
from vision.config import load_config


def parse_args():
    ap = argparse.ArgumentParser(description="Generate tracking metrics and HTML report.")
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument("--tracker", choices=["iou", "bytetrack"], default="bytetrack")
    ap.add_argument("--reid", type=int, choices=[0, 1], default=0, help="Enable HSV-based ReID relinking")
    ap.add_argument("--out", required=True, help="Output HTML path")
    ap.add_argument("--frames", type=int, default=None, help="Optional frame limit for faster experimentation")
    return ap.parse_args()


def estimate_id_switches(prev_tracks, current_tracks, thresh=0.5):
    switches = 0
    used_prev = set()
    for track in current_tracks:
        tid = track.get("id")
        if any(pt.get("id") == tid for pt in prev_tracks):
            continue
        best_i, best_idx = 0.0, None
        for idx, prev in enumerate(prev_tracks):
            if prev.get("cls") != track.get("cls"):
                continue
            i = bbox_iou(prev["bbox"], track["bbox"])
            if i > best_i:
                best_i, best_idx = i, idx
        if best_i >= thresh and best_idx not in used_prev:
            switches += 1
            used_prev.add(best_idx)
    return switches


def build_tracker(cfg_type):
    cfg = {"type": cfg_type, "iou_thresh": 0.4, "max_age": 30, "min_hits": 3, "det_high": 0.5, "det_low": 0.1}
    return make_tracker(cfg)


def write_report(path, summary, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    table_rows = "\n".join(
        f"<tr><td>{r['id']}</td><td>{html.escape(r['cls'])}</td><td>{r['frames']}</td>"
        f"<td>{r['duration_sec']:.2f}</td><td>{r['start_frame']}</td><td>{r['end_frame']}</td></tr>"
        for r in rows
    ) or "<tr><td colspan='6'>No tracks observed.</td></tr>"

    doc = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Tracking Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; background: #0e131a; color: #f8fafc; }}
    h1 {{ color: #ffd400; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #1f2933; padding: 8px; text-align: left; }}
    th {{ background: #1f2a37; }}
    tr:nth-child(even) {{ background: #111827; }}
    .meta {{ margin: 12px 0; padding: 12px; background: #111827; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Tracking Report</h1>
  <div class="meta">
    <p><strong>Video:</strong> {html.escape(summary['video'])}</p>
    <p><strong>Tracker:</strong> {html.escape(summary['tracker'])} | <strong>ReID:</strong> {summary['reid_enabled']}</p>
    <p><strong>Frames:</strong> {summary['frames']} ({summary['duration_sec']:.2f}s @ {summary['fps']:.2f} FPS)</p>
    <p><strong>Total Tracks:</strong> {summary['total_tracks']} | <strong>Avg Lifetime:</strong> {summary['avg_lifetime']:.2f} frames</p>
    <p><strong>Approx. ID Switches:</strong> {summary['id_switches']}</p>
    <p><strong>Generated:</strong> {summary['generated_at']}</p>
  </div>
  <table>
    <thead>
      <tr><th>ID</th><th>Class</th><th>Frames Seen</th><th>Duration (s)</th><th>First Frame</th><th>Last Frame</th></tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        raise SystemExit(f"Video not found: {args.video}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cfg = load_config()
    video_cfg = cfg.get("video", {})
    model_cfg = cfg.get("model", {})

    detector = YOLODetector(
        weights=model_cfg.get("weights", "yolo11n.pt"),
        imgsz=video_cfg.get("imgsz", 384),
        conf=model_cfg.get("conf", 0.25),
        iou=model_cfg.get("iou", 0.45),
        device=video_cfg.get("device"),
        engine=model_cfg.get("engine"),
    )
    tracker = build_tracker(args.tracker)
    reid = ReID(backend="hsv") if args.reid else None

    frame_idx = 0
    prev_tracks = []
    id_switches = 0
    track_stats = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        detections = detector(frame)
        tracks = tracker.update(detections)
        if reid is not None and detections and tracks:
            tracks = reid_relink(frame, tracks, detections, reid, sim_thresh=0.7, max_dist=100)

        id_switches += estimate_id_switches(prev_tracks, tracks)
        prev_tracks = [dict(t) for t in tracks]

        for t in tracks:
            tid = t["id"]
            stat = track_stats.setdefault(
                tid,
                {"id": tid, "cls": t.get("cls", "object"), "frames": 0, "start_frame": frame_idx, "end_frame": frame_idx},
            )
            stat["frames"] += 1
            stat["end_frame"] = frame_idx

        if args.frames and frame_idx >= args.frames:
            break

    cap.release()

    total_tracks = len(track_stats)
    avg_lifetime = (sum(s["frames"] for s in track_stats.values()) / total_tracks) if total_tracks else 0.0
    rows = []
    for stat in sorted(track_stats.values(), key=lambda s: s["id"]):
        duration_frames = (stat["end_frame"] - stat["start_frame"]) + 1
        rows.append(
            {
                **stat,
                "duration_sec": duration_frames / fps if fps else 0.0,
            }
        )

    summary = {
        "video": os.path.abspath(args.video),
        "tracker": args.tracker,
        "reid_enabled": bool(args.reid),
        "frames": frame_idx,
        "duration_sec": frame_idx / fps if fps else 0.0,
        "fps": fps,
        "total_tracks": total_tracks,
        "avg_lifetime": avg_lifetime,
        "id_switches": id_switches,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    write_report(args.out, summary, rows)
    print(f"[report] wrote {args.out}")


if __name__ == "__main__":
    main()
