import numpy as np

from sam_particle_counter.roi import latest_rectangle_bbox, rectangle_to_bbox


def rect(y0, x0, y1, x1):
    return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)


def test_bbox_rounds_outward_to_whole_pixels():
    assert rectangle_to_bbox(rect(1.4, 2.6, 5.2, 7.9), (10, 10)) == [1, 6, 2, 8]


def test_bbox_is_clipped_to_the_image():
    assert rectangle_to_bbox(rect(-3, -2, 12, 40), (10, 20)) == [0, 10, 0, 20]


def test_bbox_outside_the_image_is_none():
    assert rectangle_to_bbox(rect(20, 20, 30, 30), (10, 10)) is None
    assert rectangle_to_bbox(rect(-9, -9, -1, -1), (10, 10)) is None


def test_degenerate_rectangle_is_none():
    assert rectangle_to_bbox(rect(3, 3, 3, 8), (10, 10)) is None


def test_latest_rectangle_uses_the_last_shape():
    shapes = [rect(0, 0, 2, 2), rect(4, 5, 6, 7)]
    assert latest_rectangle_bbox(shapes, (10, 10)) == [4, 6, 5, 7]
    assert latest_rectangle_bbox([], (10, 10)) is None
