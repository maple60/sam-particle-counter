"""Gather reviewed exports into one machine-learning dataset (no napari).

Only exports whose metadata.yaml says ``reviewed: true`` are used. Each one
contributes its cropped image and its final (hand-fixed) labels; the area
outside the ROI was never checked, so it is left out. The dataset is::

    <output dir>/ml_dataset/
    ├─ annotations.json      COCO instance segmentation, one category "particle"
    ├─ images/<name>.png     cropped images
    └─ masks/<name>.tif      label images (0 background, 1.. one particle each)

COCO is read by most detection and segmentation libraries, and Ultralytics
can convert it to YOLO. The masks keep every particle's exact pixels, for
tools such as Cellpose or StarDist. There is no train/validation split:
how to split is left to whoever trains a model.

Building again replaces the dataset, so an export that is no longer marked
reviewed disappears from it. Files that this module did not write are kept.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import yaml

from . import __version__
from .export import DATASET_DIR_NAME, METADATA_FILENAME, iter_label_pixels

ANNOTATIONS_NAME = "annotations.json"
IMAGES_DIR = "images"
MASKS_DIR = "masks"
CATEGORY = {"id": 1, "name": "particle", "supercategory": "particle"}
# A label covering more of the image than this is most likely the background
# (SAM2 often returns the paper as one mask) that was not erased.
LARGE_LABEL_FRACTION = 0.5


@dataclass
class DatasetResult:
    folder: Path
    image_count: int = 0
    particle_count: int = 0
    # Exports that are reviewed but could not be used, and why.
    skipped: list[str] = field(default_factory=list)
    # Exports that were used but look suspicious.
    warnings: list[str] = field(default_factory=list)


def label_polygons(mask: np.ndarray, x0: int = 0, y0: int = 0) -> list[list[float]]:
    """Outer outlines of a boolean mask as COCO polygons ``[x1, y1, x2, y2, ...]``.

    ``x0`` and ``y0`` are added to every point. A particle in several pieces
    gets one polygon per piece. Pieces too small for a polygon (fewer than 3
    points) are left out; if nothing is left, the mask's bounding box is used.
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        polygons.append([float(v) for x, y in points for v in (x + x0, y + y0)])
    if polygons:
        return polygons
    ys, xs = np.nonzero(mask)
    left, top = float(xs.min() + x0), float(ys.min() + y0)
    right, bottom = float(xs.max() + x0 + 1), float(ys.max() + y0 + 1)
    return [[left, top, right, top, right, bottom, left, bottom]]


def label_annotations(
    labels: np.ndarray, image_id: int, first_id: int
) -> list[dict[str, Any]]:
    """COCO annotations for every particle in a label image.

    ``label_id`` is the particle's ID in the label image and in final_blobs.csv.
    """
    annotations = []
    for offset, (label_id, ys, xs) in enumerate(iter_label_pixels(labels)):
        x_min, x_max, y_min, y_max = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        mask = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=bool)
        mask[ys - y_min, xs - x_min] = True
        annotations.append(
            {
                "id": first_id + offset,
                "image_id": image_id,
                "category_id": CATEGORY["id"],
                "segmentation": label_polygons(mask, x_min, y_min),
                "area": int(ys.size),
                "bbox": [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1],
                "iscrowd": 0,
                "label_id": label_id,
            }
        )
    return annotations


def reviewed_exports(output_dir: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Export folders in ``output_dir`` marked reviewed, sorted by name."""
    for folder in sorted(Path(output_dir).iterdir(), key=lambda p: p.name.casefold()):
        metadata_path = folder / METADATA_FILENAME
        if folder.name == DATASET_DIR_NAME or not metadata_path.is_file():
            continue
        try:
            record = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(record, dict) and record.get("reviewed") is True:
            yield folder, record


def _clear_previous_build(folder: Path) -> None:
    """Remove what an earlier build wrote, and nothing else."""
    for name in (IMAGES_DIR, MASKS_DIR):
        if (folder / name).is_dir():
            shutil.rmtree(folder / name)
    (folder / ANNOTATIONS_NAME).unlink(missing_ok=True)


def build_dataset(output_dir: str | Path) -> DatasetResult:
    """Write ``<output_dir>/ml_dataset`` from the reviewed exports in ``output_dir``."""
    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_dir():
        raise ValueError(f"{output_dir} does not exist.")
    folder = output_dir / DATASET_DIR_NAME
    result = DatasetResult(folder)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    sources: list[tuple[Path, Path, str]] = []  # (cropped image, label TIFF, name)

    for export_folder, record in reviewed_exports(output_dir):
        name = export_folder.name
        image_path = export_folder / "cropped_image.png"
        labels_path = export_folder / "final_labels.npy"
        tiff_path = export_folder / "final_labels.tif"
        missing = [p.name for p in (image_path, labels_path, tiff_path) if not p.is_file()]
        if missing:
            result.skipped.append(f"{name}: {', '.join(missing)} missing")
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        labels = np.load(labels_path, allow_pickle=False)
        if image is None or labels.shape != image.shape[:2]:
            result.skipped.append(f"{name}: the labels do not match cropped_image.png")
            continue

        image_id = len(images) + 1
        image_annotations = label_annotations(labels, image_id, len(annotations) + 1)
        largest = max((a["area"] for a in image_annotations), default=0)
        if largest > LARGE_LABEL_FRACTION * labels.size:
            result.warnings.append(
                f"{name}: one particle covers {largest / labels.size:.0%} of the image; "
                "was the background erased?"
            )
        source = record.get("input") or {}
        images.append(
            {
                "id": image_id,
                "file_name": f"{name}.png",
                "height": int(labels.shape[0]),
                "width": int(labels.shape[1]),
                # Not part of COCO; where the crop came from.
                "export_folder": name,
                "source_image": source.get("path"),
                "source_sha256": source.get("sha256"),
                "roi_bbox_yx": (record.get("roi") or {}).get("bbox_yx"),
            }
        )
        annotations.extend(image_annotations)
        sources.append((image_path, tiff_path, name))

    if not sources:
        # Leave an existing dataset alone: the wrong folder may have been chosen.
        problems = "".join(f"\n{line}" for line in result.skipped)
        raise ValueError(
            f"No usable reviewed exports in {output_dir}. Tick "
            f"'reviewed' when exporting an image to include it.{problems}"
        )
    folder.mkdir(exist_ok=True)
    _clear_previous_build(folder)
    for subfolder in (IMAGES_DIR, MASKS_DIR):
        (folder / subfolder).mkdir()
    for image_path, tiff_path, name in sources:
        shutil.copyfile(image_path, folder / IMAGES_DIR / f"{name}.png")
        shutil.copyfile(tiff_path, folder / MASKS_DIR / f"{name}.tif")
    coco = {
        "info": {
            "description": "Particles labelled with SAM Particle Counter and reviewed by hand",
            "version": __version__,
            "date_created": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [CATEGORY],
    }
    (folder / ANNOTATIONS_NAME).write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    result.image_count = len(images)
    result.particle_count = len(annotations)
    return result
