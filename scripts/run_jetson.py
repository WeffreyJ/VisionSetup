import argparse
import os
from vision.pipeline.main import run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the Jetson profile (config-driven).")
    p.add_argument("--config", default=None, help="Explicit config path (defaults to CONFIG env or configs/jetson.yaml)")
    p.add_argument("--profile", default="jetson", help="Profile alias to use when CONFIG not set")
    p.add_argument("--frames", type=int, default=None, help="Override frame limit")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    if args.config:
        os.environ["CONFIG"] = args.config
    else:
        os.environ.setdefault("PROFILE", args.profile)

    run(frames=args.frames, debug=args.debug)
