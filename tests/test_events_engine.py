import time

from vision.events.engine import EventEngine
from vision.models import Track


class DummyTrack(Track):
    pass


def make_track(track_id, centroid, posture="standing"):
    return Track(
        track_id=track_id,
        cls="person",
        bbox=(0, 0, 0, 0),
        score=1.0,
        centroid=centroid,
        posture=posture,
    )


def test_entry_exit_events():
    engine = EventEngine(cooldown_s=0.1)
    zone = {"Zone": [(0, 0), (10, 0), (10, 10), (0, 10)]}
    track = make_track(1, (5, 5))
    events = engine.update(zone, [track])
    assert events and events[0].type == "entry"
    track_out = make_track(1, (15, 15))
    events = engine.update(zone, [track_out])
    assert any(ev.type == "exit" for ev in events)


def test_cooldown_prevents_reentry():
    engine = EventEngine(cooldown_s=10)
    zone = {"Zone": [(0, 0), (10, 0), (10, 10), (0, 10)]}
    track = make_track(1, (5, 5))
    events = engine.update(zone, [track])
    assert len(events) == 1
    events = engine.update(zone, [track])
    assert events == []
