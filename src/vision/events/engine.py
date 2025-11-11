from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

from vision.models import Event, Track
from vision.utils.geometry import point_in_poly
from vision.utils.timefmt import utc_now_iso


class EventEngine:
    def __init__(self, cooldown_s: float = 5.0) -> None:
        self.cooldown_s = cooldown_s
        self.state: Dict[Tuple[int, str], Dict[str, float]] = {}

    def update(
        self,
        zones_px: Dict[str, List[Tuple[int, int]]],
        tracks: Iterable[Track],
    ) -> List[Event]:
        now = time.time()
        counts: Dict[str, int] = defaultdict(int)
        inside_map: Dict[Tuple[int, str], bool] = {}
        centroid_map: Dict[Tuple[int, str], Tuple[int, int]] = {}
        posture_map: Dict[Tuple[int, str], str] = {}
        for track in tracks:
            for name, pts in zones_px.items():
                if len(pts) < 3:
                    continue
                inside = point_in_poly(track.centroid, pts)
                inside_map[(track.track_id, name)] = inside
                centroid_map[(track.track_id, name)] = track.centroid
                posture_map[(track.track_id, name)] = track.posture
                if inside:
                    counts[name] += 1
        events: List[Event] = []
        for key, inside in inside_map.items():
            tid, zone = key
            info = self.state.get(key, {"inside": False, "last_alert": 0.0})
            prev_inside = info.get("inside", False)
            centroid = centroid_map[key]
            posture = posture_map[key]
            if inside and not prev_inside:
                info["inside"] = True
                info["last_alert"] = now
                events.append(
                    Event(
                        type="entry",
                        ts=utc_now_iso(),
                        zone=zone,
                        track_id=tid,
                        posture=posture,
                        count_in_zone=counts[zone],
                        centroid=centroid,
                    )
                )
            elif not inside and prev_inside:
                info["inside"] = False
                events.append(
                    Event(
                        type="exit",
                        ts=utc_now_iso(),
                        zone=zone,
                        track_id=tid,
                        posture=posture,
                        count_in_zone=counts.get(zone, 0),
                        centroid=centroid,
                    )
                )
            elif inside and (now - info.get("last_alert", 0.0)) >= self.cooldown_s:
                info["last_alert"] = now
                events.append(
                    Event(
                        type="entry",
                        ts=utc_now_iso(),
                        zone=zone,
                        track_id=tid,
                        posture=posture,
                        count_in_zone=counts[zone],
                        centroid=centroid,
                    )
                )
            self.state[key] = info
        to_delete = [key for key, info in self.state.items() if not info.get("inside") and key not in inside_map]
        for key in to_delete:
            del self.state[key]
        return events
