"""Read an export folder back so the analysis can be continued (no napari).

Reopening goes in this order: read and check the export folder
(:func:`read_saved_analysis`), then find the original image and confirm it
is the same file (:func:`locate_source`, by SHA-256). Nothing is shown in
napari until both have passed; the controller then rebuilds the layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .export import LEGACY_METADATA_FILENAME, METADATA_FILENAME
from .provenance import file_sha256
from .settings import merge_settings


class MissingSourceImage(ValueError):
    """The original image is not where the export says; the user has to locate it."""


class SourceMismatch(ValueError):
    """The chosen image is not the one the analysis was made from."""


@dataclass
class SavedAnalysis:
    """A checked export folder.

    ``roi_bbox_yx`` is ``[y_min, y_max, x_min, x_max]`` in source-image
    pixels (max exclusive). Both label images cover that box.
    """

    folder: Path
    record: dict[str, Any]
    image_name: str
    source_path: Path | None
    source_sha256: str | None
    source_shape_hw: tuple[int, int]
    roi_bbox_yx: list[int]
    backend: str
    auto_labels: np.ndarray  # result before manual fixes
    final_labels: np.ndarray  # the result as exported, with manual fixes

    @property
    def reviewed(self) -> bool:
        """Whether the user marked the result as checked when exporting it."""
        return bool(self.record.get("reviewed", False))

    @property
    def run(self) -> dict[str, Any]:
        """Restore the model that made the labels, including its original revision."""
        model = self.record.get(self.backend) or {}
        counts = self.record.get("counts") or {}
        return {
            "backend": self.backend,
            "model_info": {
                key: model[key] for key in ("model", "checkpoint", "config", "revision") if key in model
            },
            f"{self.backend}_params": dict(model.get("auto_params") or {}),
            "raw_count": counts.get("sam3_raw_count") if self.backend == "sam3" else None,
            "dedup_removed_count": int(counts.get("dedup_removed_count") or 0),
            "large_removed_count": int(counts.get("large_removed_count") or 0),
            "device": model.get("device"),
            "run_at": model.get("run_at"),
            "size_filters": [dict(entry) for entry in self.record.get("size_filters") or []],
        }


def _metadata_path(path: str | Path) -> Path:
    path = Path(path)
    folder = path.parent if path.is_file() else path
    metadata_path = folder / METADATA_FILENAME
    if metadata_path.is_file():
        return metadata_path
    if (folder / LEGACY_METADATA_FILENAME).is_file():
        raise ValueError(
            f"{folder.name} was exported by an older version, which did not record "
            "the original image, so it cannot be reopened."
        )
    raise ValueError(f"No {METADATA_FILENAME} was found in {folder}.")


def _load_labels(folder: Path, name: str, shape_hw: tuple[int, int]) -> np.ndarray:
    path = folder / name
    if not path.is_file():
        raise ValueError(f"{name} is missing from {folder.name}.")
    labels = np.load(path, allow_pickle=False)
    if labels.shape != shape_hw:
        raise ValueError(f"{name} is {labels.shape}, but the ROI is {shape_hw}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} does not contain integer labels.")
    return labels.astype(np.int32)


def read_saved_analysis(path: str | Path) -> SavedAnalysis:
    """Read an export folder (or its metadata.yaml) and check that it is complete."""
    metadata_path = _metadata_path(path)
    try:
        record = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read {metadata_path.name}: {error}") from error
    if not isinstance(record, dict) or not isinstance(record.get("input"), dict):
        raise ValueError(f"{metadata_path} is not a SAM Particle Counter record.")

    source = record["input"]
    try:
        shape_hw = (int(source["height_px"]), int(source["width_px"]))
        ymin, ymax, xmin, xmax = (int(v) for v in (record.get("roi") or {})["bbox_yx"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The record does not contain the image size and the ROI.") from error
    if not (0 <= ymin < ymax <= shape_hw[0] and 0 <= xmin < xmax <= shape_hw[1]):
        raise ValueError(f"The ROI {[ymin, ymax, xmin, xmax]} is outside the image {shape_hw}.")

    folder = metadata_path.parent
    roi_shape = (ymax - ymin, xmax - xmin)
    backend = "sam3" if "sam3" in record else "sam2"
    if backend == "sam3":
        model = record["sam3"]
        params = model.get("auto_params") if isinstance(model, dict) else None
        if not isinstance(params, dict) or not params.get("prompt"):
            raise ValueError("Invalid SAM 3 parameters in metadata.yaml.")
        _, warnings = merge_settings({"sam3": params})
        if warnings:
            raise ValueError(f"Invalid SAM 3 parameters in metadata.yaml. {warnings[0]}")
    return SavedAnalysis(
        folder=folder,
        record=record,
        image_name=str(source.get("image_name") or folder.name),
        source_path=Path(source["path"]) if source.get("path") else None,
        source_sha256=source.get("sha256") or None,
        source_shape_hw=shape_hw,
        roi_bbox_yx=[ymin, ymax, xmin, xmax],
        backend=backend,
        auto_labels=_load_labels(folder, f"{backend}_labels.npy", roi_shape),
        final_labels=_load_labels(folder, "final_labels.npy", roi_shape),
    )


def locate_source(analysis: SavedAnalysis, candidate: str | Path | None = None) -> Path:
    """The original image, checked against the recorded SHA-256.

    Without ``candidate`` the recorded path is used; :class:`MissingSourceImage`
    means it is not there and the user should pick the file.
    """
    if candidate is None:
        if analysis.source_path is None or not analysis.source_path.is_file():
            where = (
                f" at {analysis.source_path}" if analysis.source_path is not None else ""
            )
            raise MissingSourceImage(f"The original image was not found{where}.")
        path = analysis.source_path
    else:
        path = Path(candidate)
        if not path.is_file():
            raise MissingSourceImage(f"{path} does not exist.")
    if analysis.source_sha256 and file_sha256(path) != analysis.source_sha256:
        raise SourceMismatch(
            f"{path.name} is not the image this analysis was made from (its SHA-256 differs)."
        )
    return path


def check_source_shape(analysis: SavedAnalysis, shape_hw: tuple[int, ...]) -> None:
    """Raise :class:`SourceMismatch` if the opened image has a different size."""
    if tuple(int(v) for v in shape_hw[:2]) != analysis.source_shape_hw:
        raise SourceMismatch(
            f"The image is {tuple(shape_hw[:2])} pixels, but the analysis was made on "
            f"{analysis.source_shape_hw}."
        )
