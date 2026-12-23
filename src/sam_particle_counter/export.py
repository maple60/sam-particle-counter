"""Per-particle measurements and export files, without napari.

The napari widget reads the arrays out of its layers and calls
:func:`write_export`; everything written to the export folder is decided
here.
"""

from __future__ import annotations

import csv
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import cv2
import numpy as np
import yaml

from .provenance import file_sha256, software_versions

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

# One folder per image and model. SAM 3 uses the <image name>_sam3 folder
# and sam3_ prefixes so comparison runs cannot overwrite a SAM2 analysis.
#
#   <output dir>/
#   ├─ particle_counts.csv      one row per export (summary_row)
#   └─ <image name>/
#      ├─ metadata.yaml         what the export was made from (build_metadata);
#      │                        also used to reopen the analysis (resume.py)
#      ├─ cropped_image.png, source_with_roi.png
#      ├─ sam2_only_overlay.png, final_overlay.png
#      ├─ sam2_labels.npy/.tif, final_labels.npy/.tif
#      └─ sam2_blobs.csv, final_blobs.csv
METADATA_FILENAME = "metadata.yaml"
METADATA_VERSION = 1
# Written by versions before 0.2 (timestamped folders, no source image path).
LEGACY_METADATA_FILENAME = "run_metadata.json"
SUMMARY_CSV_NAME = "particle_counts.csv"
# Folder that "Build ML dataset" writes into (dataset.py); no image export may use it.
DATASET_DIR_NAME = "ml_dataset"
RESERVED_NAMES = {DATASET_DIR_NAME}
EXPORT_FILES = (
    "cropped_image.png",
    "source_with_roi.png",
    "{backend}_only_overlay.png",
    "final_overlay.png",
    "{backend}_labels.npy",
    "{backend}_labels.tif",
    "final_labels.npy",
    "final_labels.tif",
    "{backend}_blobs.csv",
    "final_blobs.csv",
)
SUMMARY_PARAM_COLUMNS = [
    "points_per_side",
    "pred_iou_thresh",
    "stability_score_thresh",
    "crop_n_layers",
    "crop_n_points_downscale_factor",
    "max_area_fraction",
    "deduplicate_masks",
    "contain_thresh",
    "iou_thresh",
]
SUMMARY_COLUMNS = [
    "output_name",
    "image_name",
    "file_path",
    "file_sha256",
    "exported_at",
    "reviewed",
    "final_count",
    "sam2_count",
    "sam2_raw_count",
    "dedup_removed_count",
    "large_removed_count",
    "roi_y_min",
    "roi_y_max",
    "roi_x_min",
    "roi_x_max",
    *SUMMARY_PARAM_COLUMNS,
    "sam2_model",
    "device",
    "software_version",
    "backend",
    "sam3_model",
    "sam3_count",
    "sam3_raw_count",
    "sam3_prompt",
    "sam3_threshold",
    "sam3_mask_threshold",
    "size_filter_removed_count",
]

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


def label_centers(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The positive label IDs in ascending order and the mean (y, x) of each one's pixels."""
    labels = np.asarray(labels)
    ys, xs = np.nonzero(labels > 0)
    ids, inverse, counts = np.unique(labels[ys, xs], return_inverse=True, return_counts=True)
    centers = np.empty((ids.size, 2), dtype=np.float32)
    if ids.size:
        centers[:, 0] = np.bincount(inverse, weights=ys) / counts
        centers[:, 1] = np.bincount(inverse, weights=xs) / counts
    return ids, centers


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
    """Number of distinct positive label IDs (fast enough to run after each brush stroke)."""
    values = np.asarray(labels).ravel()
    positive = values[values > 0]
    if positive.size == 0:
        return 0
    return int(np.count_nonzero(np.bincount(positive.astype(np.int64, copy=False))))


def count_summary(
    auto_labels: np.ndarray,
    final_labels: np.ndarray,
    dedup_removed_count: int,
    large_removed_count: int = 0,
    size_filter_removed_count: int = 0,
    *,
    backend: str = "sam2",
    raw_count: int | None = None,
) -> dict[str, int]:
    """Particle counts before and after deduplication and manual fixes.

    ``sam2_raw_count_before_dedup`` counts the masks left after the too
    large ones (``large_removed_count``) were dropped. The ``manual_`` counts
    leave out the particles the size filter removed.
    """
    dedup_removed = int(dedup_removed_count)
    automatic = count_positive_labels(auto_labels)
    final_count = count_positive_labels(final_labels)
    size_filter_removed = int(size_filter_removed_count)
    manual_net = final_count - (automatic - size_filter_removed)
    if backend == "sam3":
        # A prediction completely hidden by a higher scoring one is not a visible label.
        counts = {
            "sam3_raw_count": int(raw_count) if raw_count is not None else automatic,
            "sam3_count": automatic,
        }
    else:
        counts = {
            "sam2_raw_count_before_dedup": automatic + dedup_removed,
            "sam2_after_dedup_count": automatic,
        }
    return {
        **counts,
        "dedup_removed_count": dedup_removed,
        "large_removed_count": int(large_removed_count),
        "size_filter_removed_count": size_filter_removed,
        "final_count": final_count,
        "manual_delta_count_net": manual_net,
        "manual_added_estimated": max(0, manual_net),
        "manual_removed_estimated": max(0, -manual_net),
    }


def build_metadata(
    *,
    image_name: str,
    source_path: Path | None,
    source_sha256: str | None,
    source_shape_hw: Sequence[int],
    cropped_layer_name: str,
    cropped_shape_hw: Sequence[int],
    roi_bbox_yx: list[int] | None,
    model_info: Mapping[str, Any],
    run: Mapping[str, Any],
    auto_labels: np.ndarray,
    final_labels: np.ndarray,
    auto_layer_name: str,
    final_layer_name: str,
    exported_at: datetime,
    reviewed: bool = False,
) -> dict[str, Any]:
    """Contents of metadata.yaml (see the module docstring).

    ``reviewed`` marks a result the user has checked; only those go into
    the machine-learning dataset (dataset.py).
    """
    backend = run.get("backend", "sam2")
    size_filters = [dict(entry) for entry in run.get("size_filters") or []]
    changed = int(np.count_nonzero(np.asarray(auto_labels) != np.asarray(final_labels)))
    return {
        "metadata_version": METADATA_VERSION,
        "exported_at": exported_at.isoformat(timespec="seconds"),
        "reviewed": bool(reviewed),
        "input": {
            "image_name": image_name,
            # None when the image was not opened from a file.
            "path": str(source_path) if source_path is not None else None,
            "sha256": source_sha256,
            "height_px": int(source_shape_hw[0]),
            "width_px": int(source_shape_hw[1]),
        },
        "roi": {
            "bbox_yx": [int(v) for v in roi_bbox_yx] if roi_bbox_yx is not None else None,
            "coordinates": (
                "[y_min, y_max, x_min, x_max] in pixels of the input image; "
                "the max values are exclusive, as in NumPy slices"
            ),
        },
        "cropped": {
            "layer_name": cropped_layer_name,
            "height_px": int(cropped_shape_hw[0]),
            "width_px": int(cropped_shape_hw[1]),
        },
        backend: {
            **dict(model_info),
            "device": run.get("device"),
            "run_at": run.get("run_at"),
            "auto_params": dict(run.get(f"{backend}_params") or {}),
        },
        "counts": count_summary(
            auto_labels,
            final_labels,
            int(run.get("dedup_removed_count", 0)),
            int(run.get("large_removed_count", 0)),
            sum(entry["removed_count"] for entry in size_filters),
            backend=backend,
            raw_count=run.get("raw_count"),
        ),
        # "Remove small particles" in section 4, in the order applied.
        "size_filters": size_filters,
        "hand_edits": {
            # Pixels whose label differs between the automatic result and the final
            # one, including those the size filter cleared.
            "changed_pixels": changed,
            "changed_fraction": round(changed / max(1, np.asarray(final_labels).size), 6),
        },
        "layers_used": {
            f"{backend}_layer": auto_layer_name,
            "final_layer": final_layer_name,
        },
        "files": sorted([name.format(backend=backend) for name in EXPORT_FILES] + [METADATA_FILENAME]),
        "software": software_versions(),
    }


# ---- Export folders and the summary CSV ---------------------------------


def safe_name(name: str) -> str:
    """``name`` with characters that are awkward in folder names replaced by ``_``."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in name)
    return cleaned.strip(".") or "image"


def read_summary_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Column names and rows of an existing summary CSV (empty if there is none)."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return [], []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def same_image(
    row: Mapping[str, Any], *, sha256: str, file_path: str, output_name: str, backend: str
) -> bool:
    """Whether a summary row is about this image.

    By content (SHA-256) when both sides know it, else by file path, and for
    images that did not come from a file, by export folder name.
    """
    # Older summary rows predate the model selector and always belong to SAM2.
    if (row.get("backend") or "sam2") != backend:
        return False
    if sha256 and row.get("file_sha256"):
        return row.get("file_sha256") == sha256
    if file_path and row.get("file_path"):
        return row.get("file_path") == file_path
    return (row.get("output_name") or "").casefold() == output_name.casefold()


def _folder_belongs_to_other_image(folder: Path, sha256: str, backend: str) -> bool:
    """Whether ``folder`` holds the export of a different image.

    Only a recorded SHA-256 proves that; an image that did not come from a
    file (``sha256`` empty) never matches one.
    """
    metadata_path = folder / METADATA_FILENAME
    if not metadata_path.is_file():
        return False
    try:
        record = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(record, dict):
        return False
    if ("sam3" if "sam3" in record else "sam2") != backend:
        return True
    other = (record.get("input") or {}).get("sha256")
    return bool(other) and other != sha256


def choose_output_name(
    output_dir: Path, rows: list[dict[str, str]], image_name: str, sha256: str, file_path: str,
    backend: str = "sam2",
) -> str:
    """Folder name for this image's export inside ``output_dir``.

    An image exported before with this model (same SHA-256) gets its
    old folder back, so exporting again overwrites it. Otherwise the folder is
    named after the image; when a different image already uses that name, the
    first 8 characters of the SHA-256 are added.
    """
    base = safe_name(image_name) + ("_sam3" if backend == "sam3" else "")
    for row in rows:
        if row.get("output_name") and same_image(
            row, sha256=sha256, file_path=file_path, output_name=base, backend=backend
        ):
            return row["output_name"]

    # Windows does not tell upper and lower case apart in file names.
    used = {(row.get("output_name") or "").casefold() for row in rows}
    used |= {name.casefold() for name in RESERVED_NAMES}

    def available(name: str) -> bool:
        return name.casefold() not in used and not _folder_belongs_to_other_image(
            Path(output_dir) / name, sha256, backend
        )

    candidates = [base]
    if sha256:
        # The full SHA-256 only when another image already took the short form.
        candidates += [f"{base}_{sha256[:8]}", f"{base}_{sha256}"]
    for name in candidates:
        if available(name):
            return name
    number = 2
    while not available(f"{base}_{number}"):
        number += 1
    return f"{base}_{number}"


def summary_row(metadata: Mapping[str, Any], output_name: str) -> dict[str, Any]:
    """One summary CSV row (one image and model) from the contents of metadata.yaml."""
    source = metadata["input"]
    roi = metadata["roi"]["bbox_yx"] or [None] * 4
    backend = "sam3" if "sam3" in metadata else "sam2"
    model = metadata[backend]
    params = model["auto_params"]
    counts = metadata["counts"]
    return {
        "output_name": output_name,
        "image_name": source["image_name"],
        "file_path": source["path"] or "",
        "file_sha256": source["sha256"] or "",
        "exported_at": metadata["exported_at"],
        "reviewed": bool(metadata.get("reviewed", False)),
        "final_count": counts["final_count"],
        "backend": backend,
        "sam2_count": counts.get("sam2_after_dedup_count", ""),
        "sam2_raw_count": counts.get("sam2_raw_count_before_dedup", ""),
        "sam3_count": counts.get("sam3_count", ""),
        "sam3_raw_count": counts.get("sam3_raw_count", ""),
        "sam3_prompt": params.get("prompt", ""),
        "sam3_threshold": params.get("threshold", ""),
        "sam3_mask_threshold": params.get("mask_threshold", ""),
        "dedup_removed_count": counts["dedup_removed_count"],
        # Not in exports made before 4b.
        "large_removed_count": counts.get("large_removed_count", ""),
        "size_filter_removed_count": counts.get("size_filter_removed_count", ""),
        "roi_y_min": roi[0],
        "roi_y_max": roi[1],
        "roi_x_min": roi[2],
        "roi_x_max": roi[3],
        **{name: params.get(name, "") for name in SUMMARY_PARAM_COLUMNS},
        f"{backend}_model": model.get("model", ""),
        "device": model.get("device") or "",
        "software_version": metadata["software"].get("sam-particle-counter", ""),
    }


def upsert_summary_csv(csv_path: Path, row: Mapping[str, Any]) -> Path:
    """Add ``row`` to the summary CSV, replacing the row of the same export.

    Columns a user added to the CSV are kept, and so are their values in
    the replaced row; the row keeps its place. The CSV is written to a
    temporary file first, so a failure (for example, the CSV is open in
    Excel) leaves the existing CSV as it was.
    """
    csv_path = Path(csv_path)
    existing_columns, existing_rows = read_summary_rows(csv_path)
    columns = list(SUMMARY_COLUMNS)
    columns += [name for name in existing_columns if name not in columns]
    key = str(row["output_name"]).casefold()
    rows = list(existing_rows)
    for index, existing in enumerate(rows):
        if (existing.get("output_name") or "").casefold() == key:
            added = {name: value for name, value in existing.items() if name not in SUMMARY_COLUMNS}
            rows[index] = {**added, **row}
            break
    else:
        rows.append(dict(row))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{csv_path.stem}-", suffix=".tmp", dir=csv_path.parent
    )
    try:
        # utf-8-sig so that Excel shows non-ASCII file paths correctly.
        with os.fdopen(handle, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, csv_path)
    except PermissionError as error:
        Path(temp_name).unlink(missing_ok=True)
        raise PermissionError(
            f"Could not write {csv_path}. Close it if it is open in another program."
        ) from error
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return csv_path


@dataclass(frozen=True)
class ExportResult:
    folder: Path
    output_name: str
    metadata: dict[str, Any]
    summary_csv: Path


def _write_rgb_png(path: Path, image_rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write {path}")


def write_export(
    output_dir: Path,
    *,
    image_name: str,
    source_path: str | Path | None,
    source_rgb: np.ndarray,
    cropped_rgb: np.ndarray,
    cropped_layer_name: str,
    auto_labels: np.ndarray,
    final_labels: np.ndarray,
    auto_layer_name: str,
    final_layer_name: str,
    roi_bbox_yx: list[int] | None,
    model_info: Mapping[str, Any],
    run: Mapping[str, Any],
    reviewed: bool = False,
) -> ExportResult:
    """Write one image's export folder and its row of the summary CSV.

    ``auto_labels`` is the automatic result before manual fixes and
    ``final_labels`` the fixed one; both are label images of the cropped
    image. ``roi_bbox_yx`` is the crop box in source-image pixels.
    ``run`` is what the run recorded: its parameters, the number
    of masks removed as duplicates, the device and the time.

    The summary CSV is written last, so a failed export leaves no row
    pointing at missing files.
    """
    output_dir = Path(output_dir).expanduser()
    source_path = Path(source_path) if source_path else None
    if source_path is not None and not source_path.is_file():
        source_path = None
    sha256 = file_sha256(source_path) if source_path is not None else ""
    file_path = str(source_path.resolve()) if source_path is not None else ""

    summary_csv = output_dir / SUMMARY_CSV_NAME
    _, rows = read_summary_rows(summary_csv)
    backend = run.get("backend", "sam2")
    if backend not in ("sam2", "sam3"):
        raise ValueError(f"Unknown segmentation model: {backend}")
    output_name = choose_output_name(output_dir, rows, image_name, sha256, file_path, backend)
    folder = output_dir / output_name
    folder.mkdir(parents=True, exist_ok=True)

    auto_labels = np.asarray(auto_labels, dtype=np.int32)
    final_labels = np.asarray(final_labels, dtype=np.int32)

    _write_rgb_png(folder / f"{backend}_only_overlay.png", build_overlay_with_ids(cropped_rgb, auto_labels))
    _write_rgb_png(folder / "final_overlay.png", build_overlay_with_ids(cropped_rgb, final_labels))
    _write_rgb_png(folder / "cropped_image.png", cropped_rgb)
    _write_rgb_png(folder / "source_with_roi.png", build_roi_overlay(source_rgb, roi_bbox_yx))
    write_label_artifacts(folder / f"{backend}_labels", auto_labels)
    write_label_artifacts(folder / "final_labels", final_labels)
    write_blob_csv(folder / f"{backend}_blobs.csv", auto_labels, roi_bbox_yx=roi_bbox_yx)
    write_blob_csv(folder / "final_blobs.csv", final_labels, roi_bbox_yx=roi_bbox_yx)

    metadata = build_metadata(
        image_name=image_name,
        source_path=Path(file_path) if file_path else None,
        source_sha256=sha256 or None,
        source_shape_hw=source_rgb.shape[:2],
        cropped_layer_name=cropped_layer_name,
        cropped_shape_hw=cropped_rgb.shape[:2],
        roi_bbox_yx=roi_bbox_yx,
        model_info=model_info,
        run=run,
        auto_labels=auto_labels,
        final_labels=final_labels,
        auto_layer_name=auto_layer_name,
        final_layer_name=final_layer_name,
        exported_at=datetime.now().astimezone(),
        reviewed=reviewed,
    )
    (folder / METADATA_FILENAME).write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    upsert_summary_csv(summary_csv, summary_row(metadata, output_name))
    return ExportResult(folder, output_name, metadata, summary_csv)
