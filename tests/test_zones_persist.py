from vision.models import Zone
from vision.zones.store import load_zones, save_zones
from vision.utils.geometry import denormalize_points


def test_save_and_load(tmp_path):
    zones = [Zone(name="A", points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])]
    path = tmp_path / "zones.json"
    save_zones(path, zones)
    loaded = load_zones(path)
    assert loaded[0].name == "A"
    pts = denormalize_points(loaded[0].points, 100, 100)
    assert pts[1] == (100, 0)
