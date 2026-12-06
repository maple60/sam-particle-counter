"""Per-particle measurements and export files, without napari.

The napari widget reads the arrays out of its layers and calls
:func:`write_export`; everything written to the export folder is decided
here.
"""

from __future__ import annotations

import csv
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np

BLOB_CSV_COLUMNS = [
    "id",
    "area_px",
    "centroid_x",
    "centroid_y",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "bbox_width",
    "bbox_height",
    "perimeter_px",
    "circularity",
    "major_axis_length_px",
    "minor_axis_length_px",
    "orientation_deg",
    "aspect_ratio",
    "equivalent_diameter_px",
    "convex_area_px",
    "solidity",
    "extent",
    "touches_border",
    "centroid_global_x",
    "centroid_global_y",
    "bbox_global_x_min",
    "bbox_global_y_min",
]

METADATA_FILENAME = "run_metadata.json"

# Output of glasbey.create_palette(palette_size=12, colorblind_safe=True)
# (glasbey 0.3.0). Kept as constants because importing glasbey takes about
# 25 s (numba compilation) every time the app starts.
LABEL_PALETTE = (
    "#0c71ff",
    "#df4100",
    "#e70cd2",
    "#000096",
    "#aeff0c",
    "#105149",
    "#20d2ff",
    "#18a68e",
    "#590000",
    "#65008e",
    "#b6005d",
    "#ffaa96",
)


def label_palette() -> tuple[str, ...]:
    """Hex colors for label IDs, shared by the napari layers and the overlays."""
    return LABEL_PALETTE


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def label_color(label: int) -> tuple[int, int, int]:
    """RGB color of a label ID; black for the background (0 or less)."""
    if label <= 0:
        return (0, 0, 0)
    palette = label_palette()
    return _hex_to_rgb(palette[(label - 1) % len(palette)])


def build_overlay_with_ids(image_rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Blend label colors onto the image and write each ID at its centroid."""
    blended = image_rgb.copy()
    labels = np.asarray(labels)
    foreground = labels > 0
    if np.any(foreground):
        # Color all labels at once through a per-ID lookup table.
        unique_labels, inverse = np.unique(labels[foreground], return_inverse=True)
        colors = np.asarray(
            [label_color(int(v)) for v in unique_labels],
            dtype=blended.dtype,
        )
        blended[foreground] = colors[inverse.ravel()]

    overlay = cv2.addWeighted(blended, 0.45, image_rgb, 0.55, 0.0)

    for blob in compute_blob_metrics(labels):
        cx = int(round(blob["centroid_x"]))
        cy = int(round(blob["centroid_y"]))
        cv2.putText(
            overlay,
            str(blob["id"]),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            str(blob["id"]),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return overlay


def build_roi_overlay(source_rgb: np.ndarray, roi_bbox_yx: list[int] | None) -> np.ndarray:
    """Copy of the source image with the crop box drawn on it."""
    canvas = source_rgb.copy()
    if roi_bbox_yx is None:
        return canvas
    ymin, ymax, xmin, xmax = roi_bbox_yx
    cv2.rectangle(canvas, (xmin, ymin), (xmax, ymax), (255, 140, 0), 3)
    cv2.putText(
        canvas,
        "ROI",
        (xmin, max(ymin - 8, 0)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 140, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _compute_axis_metrics(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Major/minor axis lengths and orientation from the pixel covariance."""
    if xs.size < 2:
        return float("nan"), float("nan"), float("nan")

    coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    centered = coords - coords.mean(axis=0)
    covariance = (centered.T @ centered) / coords.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]

    major_axis_length = float(4.0 * np.sqrt(eigenvalues[0]))
    minor_axis_length = float(4.0 * np.sqrt(eigenvalues[1]))
    if major_axis_length == 0.0:
        return major_axis_length, minor_axis_length, float("nan")

    major_vector = eigenvectors[:, 0]
    orientation = float(np.degrees(np.arctan2(major_vector[1], major_vector[0])))
    orientation = orientation % 180.0
    return major_axis_length, minor_axis_length, orientation


def _compute_convex_area_px(
    local_mask: np.ndarray, contours: Sequence[np.ndarray], area: int
) -> int:
    """Pixel count of the filled convex hull of one blob.

    The hull of the outer contour points equals the hull of all blob pixels,
    and it is rasterized on the blob's local mask, so the cost scales with
    the blob size instead of the whole image.
    """
    if not contours:
        return area

    points = np.concatenate([c.reshape(-1, 2) for c in contours])
    if len(points) < 3:
        return area

    hull = cv2.convexHull(points.astype(np.int32).reshape(-1, 1, 2))
    if hull is None or len(hull) < 3:
        return area

    convex_mask = np.zeros_like(local_mask, dtype=np.uint8)
    cv2.fillConvexPoly(convex_mask, hull, 1)
    convex_area = int(convex_mask.sum())
    return max(convex_area, area)


def iter_label_pixels(labels: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (label_id, ys, xs) for each positive label in ascending ID order.

    All foreground pixels are grouped by label in one pass, instead of
    comparing the whole image with every label ID.
    """
    labels = np.asarray(labels)
    ys, xs = np.nonzero(labels > 0)
    if ys.size == 0:
        return
    ids = labels[ys, xs]
    order = np.argsort(ids, kind="stable")
    ids, ys, xs = ids[order], ys[order], xs[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], ids.size]
    for start, end in zip(starts, ends):
        yield int(ids[start]), ys[start:end], xs[start:end]


def compute_blob_metrics(
    labels: np.ndarray, roi_bbox_yx: list[int] | None = None
) -> list[dict[str, Any]]:
    """One row of measurements per label ID (see BLOB_CSV_COLUMNS).

    Coordinates are in pixels of ``labels``; the ``*_global_*`` columns add
    the crop offset from ``roi_bbox_yx`` to give source-image coordinates.
    """
    labels = np.asarray(labels)
    blobs: list[dict[str, Any]] = []
    label_height, label_width = labels.shape[:2]
    global_x_offset = int(roi_bbox_yx[2]) if roi_bbox_yx is not None else 0
    global_y_offset = int(roi_bbox_yx[0]) if roi_bbox_yx is not None else 0
    for label_id, ys, xs in iter_label_pixels(labels):
        area = int(ys.size)
        y_min = int(ys.min())
        y_max = int(ys.max())
        x_min = int(xs.min())
        x_max = int(xs.max())
        bbox_width = x_max - x_min + 1
        bbox_height = y_max - y_min + 1
        # Draw the blob in its own bounding box with a 1 px empty border,
        # so contours are traced the same way as on the full image.
        local_mask = np.zeros((bbox_height + 2, bbox_width + 2), dtype=np.uint8)
        local_mask[ys - y_min + 1, xs - x_min + 1] = 1
        contours, _ = cv2.findContours(
            local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        perimeter = float(sum(cv2.arcLength(cnt, True) for cnt in contours))
        circularity = (
            float((4.0 * np.pi * area) / (perimeter * perimeter))
            if perimeter > 0.0
            else float("nan")
        )
        cx = float(xs.mean())
        cy = float(ys.mean())
        bbox_area = bbox_width * bbox_height
        major_axis_length, minor_axis_length, orientation = _compute_axis_metrics(xs, ys)
        aspect_ratio = (
            float(major_axis_length / minor_axis_length)
            if minor_axis_length > 0.0
            else float("nan")
        )
        equivalent_diameter = float(np.sqrt((4.0 * area) / np.pi))
        convex_area = _compute_convex_area_px(local_mask, contours, area)
        solidity = float(area / convex_area) if convex_area > 0 else float("nan")
        extent = float(area / bbox_area) if bbox_area > 0 else float("nan")
        touches_border = (
            x_min == 0
            or y_min == 0
            or x_max == label_width - 1
            or y_max == label_height - 1
        )

        blobs.append(
            {
                "id": label_id,
                "area_px": area,
                "centroid_x": cx,
                "centroid_y": cy,
                "bbox_x_min": x_min,
                "bbox_y_min": y_min,
                "bbox_x_max": x_max,
                "bbox_y_max": y_max,
                "bbox_width": bbox_width,
                "bbox_height": bbox_height,
                "perimeter_px": perimeter,
                "circularity": circularity,
                "major_axis_length_px": major_axis_length,
                "minor_axis_length_px": minor_axis_length,
                "orientation_deg": orientation,
                "aspect_ratio": aspect_ratio,
                "equivalent_diameter_px": equivalent_diameter,
                "convex_area_px": convex_area,
                "solidity": solidity,
                "extent": extent,
                "touches_border": touches_border,
                "centroid_global_x": cx + global_x_offset,
                "centroid_global_y": cy + global_y_offset,
                "bbox_global_x_min": x_min + global_x_offset,
                "bbox_global_y_min": y_min + global_y_offset,
            }
        )
    return blobs


def write_blob_csv(
    path: Path, labels: np.ndarray, roi_bbox_yx: list[int] | None = None
) -> None:
    rows = compute_blob_metrics(labels, roi_bbox_yx=roi_bbox_yx)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BLOB_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_label_artifacts(path_stem: Path, labels: np.ndarray) -> None:
    """Save a label image as ``<stem>.npy`` and ``<stem>.tif`` (int32)."""
    path_stem = Path(path_stem)
    labels = np.asarray(labels, dtype=np.int32)
    np.save(path_stem.with_suffix(".npy"), labels)
    tiff_path = path_stem.with_suffix(".tif")
    # Deflate instead of OpenCV's default LZW: tifffile (used by napari and
    # most Python tools) reads Deflate without the optional imagecodecs.
    tiff_params = [cv2.IMWRITE_TIFF_COMPRESSION, 8]  # 8 = Adobe Deflate
    if not cv2.imwrite(str(tiff_path), labels, tiff_params):
        raise OSError(f"Failed to write label TIFF: {tiff_path}")


def count_positive_labels(labels: np.ndarray) -> int:
    unique_labels = np.unique(np.asarray(labels, dtype=np.int32))
    return int(np.count_nonzero(unique_labels > 0))


def build_export_metadata(
    *,
    image_name: str,
    source_shape_hw: Sequence[int],
    cropped_layer_name: str,
    cropped_shape_hw: Sequence[int],
    sam2_layer_name: str,
    final_layer_name: str,
    sam2_params: dict[str, Any],
    dedup_removed_count: int,
    sam2_labels: np.ndarray,
    final_labels: np.ndarray,
    roi_bbox_yx: list[int] | None,
    output_files: list[str],
    sam2_checkpoint_and_cfg: Sequence[str],
) -> dict[str, Any]:
    """Contents of run_metadata.json."""
    dedup_removed = int(dedup_removed_count)
    sam2_after_dedup = count_positive_labels(sam2_labels)
    sam2_raw = sam2_after_dedup + dedup_removed
    final_count = count_positive_labels(final_labels)
    manual_net = final_count - sam2_after_dedup

    return {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_image_layer": image_name,
        "source_image_shape_hw": [int(v) for v in source_shape_hw[:2]],
        "cropped_layer_name": cropped_layer_name,
        "cropped_shape_hw": [int(v) for v in cropped_shape_hw[:2]],
        "roi_bbox_yx": roi_bbox_yx,
        "sam2_model": {
            "checkpoint_and_cfg": list(sam2_checkpoint_and_cfg),
            "sam2_auto_params": sam2_params,
        },
        "counts": {
            "sam2_raw_count_before_dedup": sam2_raw,
            "sam2_after_dedup_count": sam2_after_dedup,
            "dedup_removed_count": dedup_removed,
            "final_count": final_count,
            "manual_delta_count_net": manual_net,
            "manual_added_estimated": max(0, manual_net),
            "manual_removed_estimated": max(0, -manual_net),
        },
        "layers_used": {
            "sam2_layer": sam2_layer_name,
            "final_layer": final_layer_name,
        },
        "randomness": {
            "python_random_seed_explicitly_set": False,
            "numpy_random_seed_explicitly_set": False,
            "python_random_state_head": list(random.getstate()[1][:5]),
            "numpy_random_state_head": [int(v) for v in np.random.get_state()[1][:5]],
        },
        "runtime_environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "cwd": str(Path.cwd()),
        },
        "output_files": output_files,
    }


def ensure_export_dir(output_dir: Path, image_name: str) -> Path:
    """Create ``<output_dir>/<image_name>_<UTC timestamp>`` and return it."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in image_name)
    export_dir = Path(output_dir).expanduser() / f"{safe_name}_{timestamp}"
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir


def _write_rgb_png(path: Path, image_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def write_export(
    export_dir: Path,
    *,
    image_name: str,
    source_rgb: np.ndarray,
    cropped_rgb: np.ndarray,
    cropped_layer_name: str,
    sam2_labels: np.ndarray,
    final_labels: np.ndarray,
    sam2_layer_name: str,
    final_layer_name: str,
    roi_bbox_yx: list[int] | None,
    sam2_params: dict[str, Any],
    dedup_removed_count: int,
    sam2_checkpoint_and_cfg: Sequence[str],
) -> dict[str, Any]:
    """Write every export file into ``export_dir`` and return the metadata.

    ``sam2_labels`` is the SAM2 result before manual fixes and
    ``final_labels`` the fixed one; both are label images of the cropped
    image. ``roi_bbox_yx`` is the crop box in source-image pixels.
    """
    export_dir = Path(export_dir)
    sam2_labels = np.asarray(sam2_labels, dtype=np.int32)
    final_labels = np.asarray(final_labels, dtype=np.int32)

    _write_rgb_png(
        export_dir / "sam2_only_overlay.png",
        build_overlay_with_ids(cropped_rgb, sam2_labels),
    )
    _write_rgb_png(
        export_dir / "final_overlay.png",
        build_overlay_with_ids(cropped_rgb, final_labels),
    )
    _write_rgb_png(export_dir / "cropped_image.png", cropped_rgb)
    _write_rgb_png(
        export_dir / "source_with_roi.png",
        build_roi_overlay(source_rgb, roi_bbox_yx),
    )

    write_label_artifacts(export_dir / "sam2_labels", sam2_labels)
    write_label_artifacts(export_dir / "final_labels", final_labels)
    write_blob_csv(export_dir / "sam2_blobs.csv", sam2_labels, roi_bbox_yx=roi_bbox_yx)
    write_blob_csv(export_dir / "final_blobs.csv", final_labels, roi_bbox_yx=roi_bbox_yx)

    output_files = sorted(
        [p.name for p in export_dir.iterdir() if p.is_file()] + [METADATA_FILENAME]
    )
    metadata = build_export_metadata(
        image_name=image_name,
        source_shape_hw=source_rgb.shape[:2],
        cropped_layer_name=cropped_layer_name,
        cropped_shape_hw=cropped_rgb.shape[:2],
        sam2_layer_name=sam2_layer_name,
        final_layer_name=final_layer_name,
        sam2_params=sam2_params,
        dedup_removed_count=dedup_removed_count,
        sam2_labels=sam2_labels,
        final_labels=final_labels,
        roi_bbox_yx=roi_bbox_yx,
        output_files=output_files,
        sam2_checkpoint_and_cfg=sam2_checkpoint_and_cfg,
    )
    (export_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata
