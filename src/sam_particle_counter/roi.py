"""Turn a drawn ROI rectangle into the pixel box used for cropping."""

from __future__ import annotations

import numpy as np


def rectangle_to_bbox(
    vertices_yx: np.ndarray, image_shape_hw: tuple[int, int]
) -> list[int] | None:
    """Return ``[ymin, ymax, xmin, xmax]`` covering the rectangle, or None.

    The box is widened to whole pixels (floor for the minimum, ceil for the
    maximum) and clipped to the image. None means the rectangle does not
    overlap the image.
    """
    vertices = np.asarray(vertices_yx, dtype=float)
    ymin = int(np.floor(vertices[:, 0].min()))
    ymax = int(np.ceil(vertices[:, 0].max()))
    xmin = int(np.floor(vertices[:, 1].min()))
    xmax = int(np.ceil(vertices[:, 1].max()))

    h, w = (int(v) for v in image_shape_hw[:2])
    ymin = max(0, min(ymin, h))
    ymax = max(0, min(ymax, h))
    xmin = max(0, min(xmin, w))
    xmax = max(0, min(xmax, w))
    if ymin >= ymax or xmin >= xmax:
        return None
    return [ymin, ymax, xmin, xmax]


def latest_rectangle_bbox(
    shapes_data: list[np.ndarray], image_shape_hw: tuple[int, int]
) -> list[int] | None:
    """Box of the last drawn shape, or None when nothing usable is drawn."""
    if len(shapes_data) == 0:
        return None
    return rectangle_to_bbox(shapes_data[-1], image_shape_hw)
