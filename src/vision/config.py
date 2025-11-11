from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    cfg_path = Path(path or os.environ.get("VISION_CONFIG", DEFAULT_CONFIG_PATH))
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision live pipeline")
    parser.add_argument("live", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--source", default=None, help="Camera index or video path")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (0=infinite)")
    return parser.parse_args(argv)
