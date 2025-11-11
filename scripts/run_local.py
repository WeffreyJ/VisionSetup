import argparse
import os
from vision.pipeline.main import run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the Vision AI local pipeline using YAML config + env overrides.")
    p.add_argument("--config", default=None, help="Path to config YAML (defaults to CONFIG env / configs/default.yaml)")
    p.add_argument("--profile", default=None, help="Profile alias (dev, jetson, etc.)")
    p.add_argument("--source", type=int, default=None, help="Override camera index")
    p.add_argument("--backend", type=str, default=None, help="Override backend (avfoundation/default/gstreamer/any)")
    p.add_argument("--video", type=str, default=None, help="Use a video file instead of live camera")
    p.add_argument("--frames", type=int, default=None, help="Stop after N frames")
    p.add_argument("--debug", action="store_true", help="Enable capture diagnostics")
    args = p.parse_args()

    if args.config:
        os.environ["CONFIG"] = args.config
    if args.profile:
        os.environ["PROFILE"] = args.profile

    run(source=args.source, backend=args.backend, video_path=args.video, frames=args.frames, debug=args.debug)
