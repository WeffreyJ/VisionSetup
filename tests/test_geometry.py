from vision.utils.geometry import bbox_centroid, denormalize_points, normalize_points, point_in_poly


def test_point_in_poly_basic():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_poly((5, 5), square)
    assert not point_in_poly((15, 5), square)
    assert point_in_poly((0, 5), square)


def test_normalize_denormalize_roundtrip():
    pts = [(0, 0), (320, 240)]
    norm = normalize_points(pts, 320, 240)
    denorm = denormalize_points(norm, 320, 240)
    assert denorm[0] == (0, 0)
    assert denorm[1] == (320, 240)


def test_bbox_centroid():
    assert bbox_centroid((0, 0, 10, 10)) == (5, 5)
