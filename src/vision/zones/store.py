from __future__ import annotations

import json
from pathlib import Path
from typing import List

from vision.models import Zone


def load_zones(path: str | Path) -> List[Zone]:
    file = Path(path)
    if not file.exists():
        return []
    with file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh) or []
    return [Zone(name=item["name"], points=item["points"]) for item in payload]


def save_zones(path: str | Path, zones: List[Zone]) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"name": z.name, "points": z.points} for z in zones]
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(file)
