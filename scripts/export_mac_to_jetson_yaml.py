#!/usr/bin/env python3
import yaml


def main():
    src = "configs/default.yaml"
    dst = "configs/jetson.yaml"

    with open(src, "r") as f:
        cfg = yaml.safe_load(f) or {}

    cfg["profile"] = "jetson"

    video = cfg.setdefault("video", {})
    video.update({
        "backend": "gstreamer",
        "source": 0,
        "width": 1280,
        "height": 720,
        "device": "cuda",
        "frames": 600,
    })

    model = cfg.setdefault("model", {})
    model.setdefault("weights", "yolo11n.pt")

    tracker = cfg.setdefault("tracker", {})
    tracker.setdefault("name", "bytetrack")
    tracker.setdefault("iou_thresh", 0.5)
    tracker.setdefault("max_age", 30)
    tracker.setdefault("min_hits", 3)

    rules = cfg.setdefault("rules", {})
    rules.setdefault("cooldown_s", 5)

    recorder = cfg.setdefault("recorder", {})
    recorder.setdefault("clip_seconds", 6)

    with open(dst, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("wrote", dst)


if __name__ == "__main__":
    main()
