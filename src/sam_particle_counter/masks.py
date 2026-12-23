"""Image and mask handling around SAM2, without napari.

SAM2 returns one dict per mask (``segmentation``, ``predicted_iou``, ``bbox``
and so on). These functions order those masks, drop duplicates and turn them
into a label image.
"""

from __future__ import annotations

import numpy as np


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Return an RGB uint8 copy of an RGB(A) image for SAM2 and the exports.

    uint8 images are passed through. Float images in [0, 1] are scaled by
    255; any other range is stretched from its minimum to its maximum.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Please provide an RGB(A) image.")

    rgb = np.asarray(image[..., :3])
    if rgb.dtype == np.uint8:
        return rgb

    rgb_float = np.asarray(rgb, dtype=np.float32)
    rgb_float = np.nan_to_num(rgb_float, nan=0.0, posinf=255.0, neginf=0.0)

    data_min = float(np.min(rgb_float))
    data_max = float(np.max(rgb_float))

    if data_max <= 1.0 and data_min >= 0.0:
        scaled = rgb_float * 255.0
    elif data_max == data_min:
        scaled = np.zeros_like(rgb_float, dtype=np.float32)
    else:
        scaled = (rgb_float - data_min) * (255.0 / (data_max - data_min))

    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def masks_to_label_image(masks: list[dict], image_shape: tuple[int, int]) -> np.ndarray:
    """Paint masks into one label image; mask ``i`` gets ID ``i + 1``.

    Where masks overlap, the later mask wins.
    """
    label_image = np.zeros(image_shape, dtype=np.int32)
    for idx, ann in enumerate(masks, start=1):
        mask = ann.get("segmentation")
        if mask is None:
            continue
        label_image[np.asarray(mask, dtype=bool)] = idx
    return label_image


def sort_masks_by_position(masks: list[dict], method: str) -> list[dict]:
    """Sort masks top to bottom, then left to right.

    ``method`` is ``"centroid"`` (mask centroid) or ``"bbox"`` (top-left
    corner of SAM2's ``bbox``). Masks without a position go last.
    """

    def sort_key(ann: dict) -> tuple[float, float]:
        if method == "bbox":
            bbox = ann.get("bbox")
            if bbox is None or len(bbox) < 2:
                return (np.inf, np.inf)
            x, y = bbox[0], bbox[1]
            return float(y), float(x)

        if method != "centroid":
            raise ValueError("method must be 'centroid' or 'bbox'")

        mask = ann.get("segmentation")
        if mask is None:
            return (np.inf, np.inf)
        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            return (np.inf, np.inf)
        return float(np.mean(ys)), float(np.mean(xs))

    return sorted(masks, key=sort_key)


def mask_overlap_stats(mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, float]:
    """IoU and containment of two binary masks.

    ``contain`` is the intersection divided by the smaller mask's area, so it
    is 1.0 when one mask lies entirely inside the other.
    """
    inter = float(np.logical_and(mask_a, mask_b).sum())
    area_a = float(mask_a.sum())
    area_b = float(mask_b.sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    iou = inter / union if union > 0 else 0.0
    contain = inter / min(area_a, area_b) if min(area_a, area_b) > 0 else 0.0
    return {
        "intersection": inter,
        "area_a": area_a,
        "area_b": area_b,
        "iou": iou,
        "contain": contain,
    }


def _bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1) around the mask's pixels (end exclusive), or None if it is empty."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _overlap_stats(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    box_a: tuple[int, int, int, int] | None,
    box_b: tuple[int, int, int, int] | None,
    area_a: float,
    area_b: float,
) -> dict[str, float]:
    """mask_overlap_stats, computed only where the masks can have pixels."""
    inter = union = 0.0
    if box_a is not None and box_b is not None:
        y0, y1 = max(box_a[0], box_b[0]), min(box_a[1], box_b[1])
        x0, x1 = max(box_a[2], box_b[2]), min(box_a[3], box_b[3])
        if y0 < y1 and x0 < x1:
            inter = float(np.logical_and(mask_a[y0:y1, x0:x1], mask_b[y0:y1, x0:x1]).sum())
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    smaller = min(area_a, area_b)
    contain = inter / smaller if smaller > 0 else 0.0
    return {
        "intersection": inter,
        "area_a": area_a,
        "area_b": area_b,
        "iou": iou,
        "contain": contain,
    }


def drop_large_masks(sam_masks: list[dict], max_area: float) -> tuple[list[dict], list[dict]]:
    """Split masks into those of at most ``max_area`` pixels and the larger ones.

    SAM2 often returns the background (the paper around the particles) as
    one mask; it is far larger than any particle.
    """
    kept, dropped = [], []
    for mask in sam_masks:
        area = mask.get("area")
        if area is None:
            area = int(np.count_nonzero(mask["segmentation"]))
        (dropped if area > max_area else kept).append(mask)
    return kept, dropped


def small_labels(labels: np.ndarray, min_percent: float) -> tuple[np.ndarray, float]:
    """IDs whose area is below ``min_percent`` % of the median area, and that limit in pixels.

    Relative to the median, so one value suits photos taken at different scales.
    """
    values = np.asarray(labels).ravel()
    areas = np.bincount(values[values > 0].astype(np.int64, copy=False))
    if not areas.size:
        return np.empty(0, dtype=np.int64), 0.0
    min_area = float(np.median(areas[areas > 0])) * min_percent / 100
    return np.flatnonzero((areas > 0) & (areas < min_area)), min_area


def deduplicate_masks(
    masks: list[dict],
    contain_thresh: float = 0.9,
    iou_thresh: float = 0.7,
    score_key: str = "predicted_iou",
) -> tuple[list[dict], list[tuple[int, int, dict[str, float]]]]:
    """Drop masks that duplicate another mask.

    Two masks are duplicates when ``contain >= contain_thresh`` or
    ``iou >= iou_thresh``; the one with the lower ``score_key`` is removed.
    Returns the kept masks in their original order and the removed pairs as
    ``(kept_index, removed_index, stats)``.
    """

    def _score_value(mask: dict) -> float:
        value = mask.get(score_key, 0.0)
        if np.isscalar(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0
        return 0.0

    n_masks = len(masks)
    removed: set[int] = set()
    removed_pairs: list[tuple[int, int, dict[str, float]]] = []
    segmentations = [
        None if m.get("segmentation") is None else np.asarray(m["segmentation"], dtype=bool)
        for m in masks
    ]
    # Each mask is compared only inside the box around both masks (outside it
    # both are empty), and masks whose boxes do not touch never overlap. The
    # numbers are the same as mask_overlap_stats on the whole masks.
    boxes = [None if seg is None else _bounding_box(seg) for seg in segmentations]
    areas = [0.0 if seg is None else float(seg.sum()) for seg in segmentations]

    for i in range(n_masks):
        if i in removed:
            continue

        mask_i = segmentations[i]
        if mask_i is None:
            continue

        for j in range(i + 1, n_masks):
            if j in removed:
                continue

            mask_j = segmentations[j]
            if mask_j is None:
                continue

            stats = _overlap_stats(mask_i, mask_j, boxes[i], boxes[j], areas[i], areas[j])
            if stats["contain"] < contain_thresh and stats["iou"] < iou_thresh:
                continue

            score_i = _score_value(masks[i])
            score_j = _score_value(masks[j])

            if score_i >= score_j:
                removed.add(j)
                removed_pairs.append((i, j, stats))
            else:
                removed.add(i)
                removed_pairs.append((j, i, stats))
                break

    kept_masks = [m for idx, m in enumerate(masks) if idx not in removed]
    return kept_masks, removed_pairs
