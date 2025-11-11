from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

from vision.models import BBox, Pt

PointPx = Tuple[int, int]


def point_in_poly(pt_px: PointPx, poly_px: Sequence[PointPx]) -> bool:
    """Return True if point is inside polygon (including edges)."""
    if len(poly_px) < 3:
        return False
    x, y = pt_px
    inside = False
    prev = poly_px[-1]
    for curr in poly_px:
        x1, y1 = prev
        x2, y2 = curr
        if _point_on_segment(x, y, x1, y1, x2, y2):
            return True
        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
        )
        if intersects:
            inside = not inside
        prev = curr
    return inside


def _point_on_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    min_x, max_x = sorted((x1, x2))
    min_y, max_y = sorted((y1, y2))
    if not (min_x - 1e-6 <= px <= max_x + 1e-6 and min_y - 1e-6 <= py <= max_y + 1e-6):
        return False
    dx = x2 - x1
    dy = y2 - y1
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return abs(px - x1) < 1e-6 and abs(py - y1) < 1e-6
    if abs(dx) >= abs(dy):
        t = (px - x1) / (dx + 1e-12)
        expected_y = y1 + dy * t
        return abs(expected_y - py) < 1e-3
    t = (py - y1) / (dy + 1e-12)
    expected_x = x1 + dx * t
    return abs(expected_x - px) < 1e-3


def normalize_points(points_px: Iterable[PointPx], width: int, height: int) -> List[Pt]:
    """Return normalized coordinates in [0,1]."""
    return [(_clamp(x / width), _clamp(y / height)) for x, y in points_px]


def denormalize_points(points_norm: Iterable[Pt], width: int, height: int) -> List[PointPx]:
    return [(int(round(x * width)), int(round(y * height))) for x, y in points_norm]


def inflate_polygon(poly_px: Sequence[PointPx], px: int) -> List[PointPx]:
    if px <= 0:
        return list(poly_px)
    return [(x, y - px) for x, y in poly_px]


def bbox_centroid(b: BBox) -> PointPx:
    x1, y1, x2, y2 = b
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))


def _clamp(val: float) -> float:
    return min(1.0, max(0.0, val))
