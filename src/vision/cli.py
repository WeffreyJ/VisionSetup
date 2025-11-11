from __future__ import annotations

import argparse
import sys

from .config import load_config
from .pipeline.main import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vision", description="Vision single-window pipeline")
    sub = parser.add_subparsers(dest="cmd")

    live = sub.add_parser("live", help="Run the live pipeline")
    live.add_argument("--config", default="configs/default.yaml")
    live.add_argument("--source", default=None, help="Camera index or video path override")
    live.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (0=infinite)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd != "live":
        parser.print_help()
        return 1
    cfg = load_config(args.config)
    if args.source is not None:
        cfg.setdefault("video", {})["source"] = args.source
    if args.max_frames is not None:
        cfg.setdefault("video", {})["max_frames"] = args.max_frames
    run_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
