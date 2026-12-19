"""Run SAM2 automatic or SAM 3 text segmentation with progress and cancel.

SAM2AutomaticMaskGenerator gives no progress of its own. It encodes the
whole image and, with ``crop_n_layers`` > 0, smaller tiles of it, and for
each one predicts masks for its grid of points in batches. Here the
generator's ``predictor.set_image`` and ``_process_batch`` are wrapped for
the duration of one run, so each encoded image and each batch counts as one
step. The same wrappers stop the run, between steps, when it is canceled.

This runs in a background thread in the panel. ``progress`` and
``is_cancelled`` are called from that thread.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any, Callable

import numpy as np

from . import masks, sam2_model, sam3_model
from .export import count_positive_labels
from .i18n import tr
from .sam3_model import Sam3Params

# progress(done, total); total 0 means the amount of work is not known yet
# (the model is loading).
ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class AutoParams:
    """Parameters of one SAM2 run; recorded in metadata.yaml as ``sam2.auto_params``."""

    points_per_side: int = 56
    pred_iou_thresh: float = 0.84
    stability_score_thresh: float = 0.90
    crop_n_layers: int = 1
    crop_n_points_downscale_factor: int = 1
    # Masks larger than this share of the crop are dropped (the background).
    max_area_fraction: float = 0.30
    deduplicate_masks: bool = True
    contain_thresh: float = 0.90
    iou_thresh: float = 0.70
    score_key: str = "predicted_iou"

    def generator_params(self) -> dict[str, Any]:
        """The parameters SAM2's mask generator takes."""
        return {
            "points_per_side": self.points_per_side,
            "pred_iou_thresh": self.pred_iou_thresh,
            "stability_score_thresh": self.stability_score_thresh,
            "crop_n_layers": self.crop_n_layers,
            "crop_n_points_downscale_factor": self.crop_n_points_downscale_factor,
        }

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


# Values the panel and the settings file accept: (minimum, maximum, step).
# An integer step means an integer parameter.
PARAMETER_RANGES: dict[str, tuple[float, float, float]] = {
    "points_per_side": (8, 128, 1),
    "pred_iou_thresh": (0.0, 1.0, 0.01),
    "stability_score_thresh": (0.0, 1.0, 0.01),
    "crop_n_layers": (0, 3, 1),
    "crop_n_points_downscale_factor": (1, 4, 1),
    "max_area_fraction": (0.01, 1.0, 0.01),
    "contain_thresh": (0.0, 1.0, 0.01),
    "iou_thresh": (0.0, 1.0, 0.01),
}
# Shown in the panel and written in the settings file, in this order;
# score_key stays at its default.
PARAMETER_NAMES = (
    "points_per_side",
    "pred_iou_thresh",
    "stability_score_thresh",
    "crop_n_layers",
    "crop_n_points_downscale_factor",
    "max_area_fraction",
    "deduplicate_masks",
    "contain_thresh",
    "iou_thresh",
)


class Cancelled(Exception):
    """The run was canceled before it finished."""


RunParams = AutoParams | Sam3Params


def backend_for(params: RunParams) -> str:
    return "sam3" if isinstance(params, Sam3Params) else "sam2"


@dataclass
class SegmentationResult:
    labels: np.ndarray  # 0 background, 1.. one particle each, numbered top-left first
    raw_count: int  # masks returned by the model
    removed_count: int  # masks dropped as duplicates
    large_removed_count: int  # masks dropped as too large (the background)
    params: RunParams
    device: str | None
    run_at: str
    seconds: float

    @property
    def count(self) -> int:
        """Particles in the label image (a mask hidden under later ones is not counted)."""
        return count_positive_labels(self.labels)

    def run_record(self) -> dict[str, Any]:
        """What the labels layer keeps about the run (and the export records)."""
        backend = backend_for(self.params)
        model = sam3_model if backend == "sam3" else sam2_model
        return {
            "backend": backend,
            "model_info": model.model_record(),
            f"{backend}_params": asdict(self.params),
            "raw_count": self.raw_count,
            "dedup_removed_count": self.removed_count,
            "large_removed_count": self.large_removed_count,
            "device": self.device,
            "run_at": self.run_at,
        }


def count_steps(generator: Any) -> int | None:
    """Steps one ``generate()`` call takes: per crop, one encoding and its point batches.

    None if ``generator`` does not look like SAM2's mask generator.
    """
    try:
        grids = generator.point_grids
        per_batch = int(generator.points_per_batch)
        # Crop layer L splits the image into 2^L x 2^L tiles (generate_crop_boxes).
        crops = [(2**layer) ** 2 for layer in range(int(generator.crop_n_layers) + 1)]
    except (AttributeError, TypeError, ValueError):
        return None
    if len(grids) < len(crops) or per_batch <= 0:
        return None
    return sum(n * (1 + math.ceil(len(grids[layer]) / per_batch)) for layer, n in enumerate(crops))


def _generate(
    generator: Any,
    image_rgb: np.ndarray,
    progress: ProgressCallback,
    is_cancelled: Callable[[], bool],
) -> list[dict]:
    total = count_steps(generator)
    predictor = getattr(generator, "predictor", None)
    if total is None or predictor is None or not hasattr(generator, "_process_batch"):
        # Not SAM2's generator (tests use simple fakes): run without steps.
        if is_cancelled():
            raise Cancelled
        return generator.generate(image_rgb)

    done = 0
    progress(done, total)

    def step(original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal done
            if is_cancelled():
                raise Cancelled
            result = original(*args, **kwargs)
            done += 1
            progress(min(done, total), total)
            return result

        return wrapper

    # Instance attributes hide the class methods for this run only.
    generator._process_batch = step(generator._process_batch)
    predictor.set_image = step(predictor.set_image)
    try:
        result = generator.generate(image_rgb)
    finally:
        del generator._process_batch
        del predictor.set_image
    if is_cancelled():
        raise Cancelled
    return result


def _sam3_labels(
    instances: np.ndarray, scores: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Resolve overlaps by confidence, then number visible particles by centroid."""
    if instances.ndim != 3 or scores.shape != (len(instances),):
        raise ValueError("Expected one SAM 3 score per mask.")
    # Transformers can return an empty tensor at the internal resolution.
    if len(instances) and instances.shape[1:] != shape:
        raise ValueError(f"SAM 3 masks have shape {instances.shape[1:]}, expected {shape}.")
    labels = np.zeros(shape, dtype=np.int32)
    centers = []
    for index in np.argsort(-scores, kind="stable"):
        # A single label per pixel. Tied scores keep the first prediction.
        ys, xs = np.nonzero(instances[index])
        free = labels[ys, xs] == 0
        if free.any():
            ys, xs = ys[free], xs[free]
            centers.append((ys.mean(), xs.mean(), len(centers) + 1))
            labels[ys, xs] = len(centers)
    lookup = np.zeros(len(centers) + 1, dtype=np.int32)
    for label, (_, _, old) in enumerate(sorted(centers), 1):
        lookup[old] = label
    return lookup[labels]


def segment(
    models: Any,
    image_rgb: np.ndarray,
    params: RunParams,
    progress: ProgressCallback | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> SegmentationResult:
    """Find particles in an RGB uint8 image and return them as one label image.

    ``models`` is the selected Sam2Models or Sam3Models. Raises :class:`Cancelled`
    if ``is_cancelled()`` becomes true; the model stays loaded for the next run.
    """
    progress = progress or (lambda done, total: None)
    is_cancelled = is_cancelled or (lambda: False)
    started = time.monotonic()
    run_at = datetime.now().astimezone().isoformat(timespec="seconds")

    progress(0, 0)  # loading the model, which may take a while the first time
    if is_cancelled():
        raise Cancelled
    if isinstance(params, Sam3Params):
        if not params.prompt.strip():
            raise ValueError(tr("sam3.empty"))
        models.load()
        if is_cancelled():
            raise Cancelled
        # One forward pass, with no point grid or SAM2 background filters.
        progress(0, 1)
        instances, scores = models.predict(image_rgb, params)
        if is_cancelled():
            raise Cancelled
        progress(1, 1)
        labels = _sam3_labels(instances, scores, image_rgb.shape[:2])
        if is_cancelled():
            raise Cancelled
        return SegmentationResult(
            labels=labels,
            raw_count=len(scores),
            removed_count=0,
            large_removed_count=0,
            params=params,
            device=models.device,
            run_at=run_at,
            seconds=time.monotonic() - started,
        )
    generator = models.mask_generator(**params.generator_params())
    if is_cancelled():
        raise Cancelled
    sam2_masks = _generate(generator, image_rgb, progress, is_cancelled)
    raw_count = len(sam2_masks)

    # Before deduplication: a background mask with a high score would
    # otherwise remove every particle it contains.
    height, width = image_rgb.shape[:2]
    sam2_masks, too_large = masks.drop_large_masks(
        sam2_masks, params.max_area_fraction * height * width
    )
    sam2_masks = masks.sort_masks_by_position(sam2_masks, method="centroid")
    removed: list = []
    if params.deduplicate_masks:
        sam2_masks, removed = masks.deduplicate_masks(
            sam2_masks,
            contain_thresh=params.contain_thresh,
            iou_thresh=params.iou_thresh,
            score_key=params.score_key,
        )
    labels = masks.masks_to_label_image(sam2_masks, image_rgb.shape[:2])
    return SegmentationResult(
        labels=labels,
        raw_count=raw_count,
        removed_count=len(removed),
        large_removed_count=len(too_large),
        params=params,
        device=getattr(models, "device", None),
        run_at=run_at,
        seconds=time.monotonic() - started,
    )
