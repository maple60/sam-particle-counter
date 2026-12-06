import numpy as np
import pytest

from sam_particle_counter import masks


def box_mask(shape, y0, x0, y1, x1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def ann(mask, score=0.9):
    ys, xs = np.nonzero(mask)
    return {
        "segmentation": mask,
        "predicted_iou": score,
        "bbox": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
    }


class TestToRgbUint8:
    def test_uint8_rgb_is_returned_as_is(self):
        image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        assert np.array_equal(masks.to_rgb_uint8(image), image)

    def test_alpha_channel_is_dropped(self):
        image = np.zeros((2, 2, 4), dtype=np.uint8)
        assert masks.to_rgb_uint8(image).shape == (2, 2, 3)

    def test_float_in_unit_range_is_scaled_by_255(self):
        image = np.full((1, 1, 3), 0.5, dtype=np.float32)
        assert masks.to_rgb_uint8(image)[0, 0, 0] == 127

    def test_other_ranges_are_stretched(self):
        image = np.array([[[0, 1000, 2000]]], dtype=np.uint16)
        assert masks.to_rgb_uint8(image).tolist() == [[[0, 127, 255]]]

    def test_constant_image_becomes_black(self):
        image = np.full((2, 2, 3), 7.0)
        assert not masks.to_rgb_uint8(image).any()

    def test_grayscale_is_rejected(self):
        with pytest.raises(ValueError):
            masks.to_rgb_uint8(np.zeros((4, 4)))


def test_masks_to_label_image_numbers_masks_in_order():
    shape = (10, 10)
    a = ann(box_mask(shape, 0, 0, 3, 3))
    b = ann(box_mask(shape, 5, 5, 8, 8))
    labels = masks.masks_to_label_image([a, b], shape)
    assert labels.dtype == np.int32
    assert labels[1, 1] == 1 and labels[6, 6] == 2
    assert np.count_nonzero(labels) == 18


def test_mask_polygons_are_yx_and_skip_tiny_contours():
    mask = box_mask((10, 10), 2, 4, 6, 9)
    mask[0, 0] = True  # a single pixel has fewer than 3 contour points
    polygons = masks.mask_polygons_yx(mask)
    assert len(polygons) == 1
    ys, xs = polygons[0][:, 0], polygons[0][:, 1]
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (2, 5, 4, 8)


def test_masks_to_polygons_carries_scores():
    shape = (10, 10)
    polygons, scores = masks.masks_to_polygons(
        [ann(box_mask(shape, 0, 0, 4, 4), 0.8), {"segmentation": None}]
    )
    assert len(polygons) == 1
    assert scores == [pytest.approx(0.8)]


def test_sort_by_centroid_goes_top_to_bottom_then_left_to_right():
    shape = (20, 20)
    low = ann(box_mask(shape, 15, 0, 18, 3))
    top_right = ann(box_mask(shape, 0, 15, 3, 18))
    top_left = ann(box_mask(shape, 0, 0, 3, 3))
    ordered = masks.sort_masks_by_position([low, top_right, top_left], "centroid")
    assert ordered == [top_left, top_right, low]


def test_sort_by_bbox_uses_the_top_left_corner():
    shape = (20, 20)
    a = ann(box_mask(shape, 5, 0, 6, 1))
    b = ann(box_mask(shape, 1, 10, 2, 11))
    assert masks.sort_masks_by_position([a, b], "bbox") == [b, a]


def test_sort_rejects_unknown_method():
    with pytest.raises(ValueError):
        masks.sort_masks_by_position([ann(box_mask((4, 4), 0, 0, 2, 2))], "area")


def test_overlap_stats():
    a = box_mask((10, 10), 0, 0, 4, 4)  # 16 px
    b = box_mask((10, 10), 0, 0, 2, 2)  # 4 px, inside a
    stats = masks.mask_overlap_stats(a, b)
    assert stats["iou"] == pytest.approx(4 / 16)
    assert stats["contain"] == pytest.approx(1.0)


class TestDeduplicate:
    def test_contained_mask_with_lower_score_is_removed(self):
        shape = (10, 10)
        big = ann(box_mask(shape, 0, 0, 6, 6), 0.95)
        inner = ann(box_mask(shape, 1, 1, 3, 3), 0.90)
        other = ann(box_mask(shape, 7, 7, 9, 9), 0.50)
        kept, removed = masks.deduplicate_masks([big, inner, other])
        assert kept == [big, other]
        assert [(i, j) for i, j, _ in removed] == [(0, 1)]

    def test_higher_score_wins_even_when_it_comes_later(self):
        shape = (10, 10)
        first = ann(box_mask(shape, 0, 0, 5, 5), 0.70)
        second = ann(box_mask(shape, 0, 0, 5, 6), 0.99)  # IoU 25/30 > 0.7
        kept, removed = masks.deduplicate_masks([first, second])
        assert kept == [second]
        assert [(i, j) for i, j, _ in removed] == [(1, 0)]

    def test_masks_below_both_thresholds_are_kept(self):
        shape = (10, 10)
        a = ann(box_mask(shape, 0, 0, 4, 4))
        b = ann(box_mask(shape, 2, 2, 6, 6))  # IoU 4/28, contain 4/16
        kept, removed = masks.deduplicate_masks([a, b])
        assert kept == [a, b] and removed == []

    def test_thresholds_are_configurable(self):
        shape = (10, 10)
        a = ann(box_mask(shape, 0, 0, 4, 4), 0.9)
        b = ann(box_mask(shape, 2, 2, 6, 6), 0.8)
        kept, _ = masks.deduplicate_masks([a, b], contain_thresh=0.2, iou_thresh=0.9)
        assert kept == [a]
