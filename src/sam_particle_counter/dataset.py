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

Each source image is used once. When an image has several reviewed exports
(its SAM2 and its SAM 3 analysis), only the one exported last is used: the
same image twice, with two sets of labels, would contradict itself in
training and could land in both the training and the validation set.

Building again first removes the images and masks that the last build
listed in its annotations.json, so an export that is no longer marked
reviewed disappears from it. Other files are kept, also those a user put in
images/ or masks/.
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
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


Point = tuple[int, int]


def _outlines(mask: np.ndarray) -> list[list[Point]]:
    """The outline of each piece of a boolean mask, along the pixel edges.

    Pixel (row r, column c) is the square from (x=c, y=r) to (c + 1, r + 1):
    the COCO convention, which its bboxes and areas also follow. Tracing the
    pixel centres instead (OpenCV's contours) would make the polygon half a
    pixel too small all round, and a 2 x 2 particle would be filled as 1 x 1.

    Pixels that touch only at a corner are one piece, as in OpenCV. The
    outlines of holes are left out: a COCO polygon cannot have holes.
    """
    padded = np.pad(mask.astype(bool), 1)
    inside = padded[1:-1, 1:-1]
    # Every edge between a mask pixel and a pixel outside it, directed so that
    # the mask is on its right (clockwise on screen around a piece).
    following: dict[Point, list[Point]] = defaultdict(list)
    sides = (
        (padded[:-2, 1:-1], (0, 0), (1, 0)),  # top, left to right
        (padded[1:-1, 2:], (1, 0), (1, 1)),  # right, downwards
        (padded[2:, 1:-1], (1, 1), (0, 1)),  # bottom, right to left
        (padded[1:-1, :-2], (0, 1), (0, 0)),  # left, upwards
    )
    for neighbour, (sx, sy), (ex, ey) in sides:
        rows, cols = np.nonzero(inside & ~neighbour)
        for r, c in zip(rows.tolist(), cols.tolist()):
            following[(c + sx, r + sy)].append((c + ex, r + ey))

    used: set[tuple[Point, Point]] = set()
    outlines = []
    for start, ends in list(following.items()):
        for end in ends:
            edge = (start, end)
            points = []
            while edge not in used:
                used.add(edge)
                (x, y), (nx, ny) = edge
                points.append((x, y))
                options = following[(nx, ny)]
                after = options[0]
                if len(options) > 1:
                    # Two pieces touch at this corner: turn left, around both.
                    left = (nx + ny - y, ny - nx + x)
                    after = left if left in options else after
                edge = ((nx, ny), after)
            if points and _area2(points) > 0:  # holes go the other way round
                outlines.append(_corners(points))
    return outlines


def _area2(points: list[Point]) -> int:
    """Twice the signed area; positive for an outline going clockwise on screen."""
    total = 0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return total


def _corners(points: list[Point]) -> list[Point]:
    """Leave out the points in the middle of straight runs."""
    kept = []
    for i, (x, y) in enumerate(points):
        (px, py), (nx, ny) = points[i - 1], points[(i + 1) % len(points)]
        if (x - px, y - py) != (nx - x, ny - y):
            kept.append((x, y))
    return kept


def label_polygons(mask: np.ndarray, x0: int = 0, y0: int = 0) -> list[list[float]]:
    """Outlines of a boolean mask as COCO polygons ``[x1, y1, x2, y2, ...]``.

    The polygons run along the pixel edges, so filling them in (as COCO
    tools do) gives back exactly the mask's pixels, with any holes filled.
    ``x0`` and ``y0`` are added to every point. A particle in several pieces
    gets one polygon per piece.
    """
    return [
        [float(v) for x, y in outline for v in (x + x0, y + y0)] for outline in _outlines(mask)
    ]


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


def _exported_at(record: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(str(record.get("exported_at")))
    except ValueError:
        return None


def one_export_per_image(
    exports: list[tuple[Path, dict[str, Any]]], skipped: list[str]
) -> list[tuple[Path, dict[str, Any]]]:
    """Keep the export made last of each source image (same SHA-256), in the given order.

    The others are reported in ``skipped``. Images without a SHA-256 (not
    opened from a file) cannot be matched and are all kept.
    """
    latest: dict[str, tuple[Path, dict[str, Any]]] = {}
    for folder, record in exports:
        sha256 = (record.get("input") or {}).get("sha256")
        if not sha256:
            continue
        kept = latest.get(sha256)
        if kept is None:
            latest[sha256] = (folder, record)
            continue
        time, kept_time = _exported_at(record), _exported_at(kept[1])
        try:
            if time and kept_time and time > kept_time:
                latest[sha256] = (folder, record)
        except TypeError:  # one time with a time zone and one without: keep the first
            pass
    used = []
    for folder, record in exports:
        sha256 = (record.get("input") or {}).get("sha256")
        if sha256 and latest[sha256][0] != folder:
            skipped.append(
                f"{folder.name}: {latest[sha256][0].name} is a later reviewed export "
                "of the same image"
            )
        else:
            used.append((folder, record))
    return used


def _previous_build(folder: Path) -> list[Path]:
    """The images and masks the last build wrote, as its annotations.json lists them."""
    try:
        coco = json.loads((folder / ANNOTATIONS_NAME).read_text(encoding="utf-8"))
        names = [image["file_name"] for image in coco["images"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    files = []
    for name in names:
        # Only plain file names: never anything outside the dataset folder.
        if isinstance(name, str) and name.endswith(".png") and Path(name).name == name:
            files += [folder / IMAGES_DIR / name, folder / MASKS_DIR / f"{name[:-4]}.tif"]
    return files


def _clear_previous_build(folder: Path) -> None:
    """Remove what the last build wrote, and nothing else."""
    for path in _previous_build(folder):
        path.unlink(missing_ok=True)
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

    exports = one_export_per_image(list(reviewed_exports(output_dir)), result.skipped)
    for export_folder, record in exports:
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
        (folder / subfolder).mkdir(exist_ok=True)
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
