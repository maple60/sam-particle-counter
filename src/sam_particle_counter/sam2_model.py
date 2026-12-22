"""Load SAM2 models, without napari.

torch, sam2 and huggingface_hub are imported only when needed, so the rest
of the package (and the tests) work without loading them.

The checkpoint is downloaded from Hugging Face the first time it is needed
and kept in the Hugging Face cache, so later runs work offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .environment import current_device_report, select_device

MODEL_ID = "facebook/sam2.1-hiera-large"
CHECKPOINT_FILENAME = "sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
CHECKPOINT_SIZE_TEXT = "about 900 MB"

# Where the old setup script (setup/setup_sam2.*) put the same checkpoint.
# Reused when present so that existing installs do not download it again.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_CHECKPOINT = PROJECT_ROOT / "sam2_repo" / "checkpoints" / CHECKPOINT_FILENAME

# NMS thresholds passed to SAM2AutomaticMaskGenerator (not exposed in the UI).
BOX_NMS_THRESH = 0.55
CROP_NMS_THRESH = 0.55


def model_record() -> dict[str, str]:
    """The SAM2 model as recorded in metadata.yaml."""
    return {"model": MODEL_ID, "checkpoint": CHECKPOINT_FILENAME, "config": MODEL_CFG}


def cached_checkpoint() -> Path | None:
    """The checkpoint if it is already on this computer, else None."""
    if LEGACY_CHECKPOINT.is_file():
        return LEGACY_CHECKPOINT
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(MODEL_ID, CHECKPOINT_FILENAME)
    return Path(cached) if isinstance(cached, str) else None


def ensure_checkpoint(notify: Callable[[str], None] | None = None) -> Path:
    """Path to the checkpoint, downloading it first if needed."""
    checkpoint = cached_checkpoint()
    if checkpoint is not None:
        return checkpoint
    if notify is not None:
        notify(
            f"Downloading the SAM2 checkpoint {MODEL_ID} ({CHECKPOINT_SIZE_TEXT}). "
            "This happens only once."
        )
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=MODEL_ID, filename=CHECKPOINT_FILENAME))


class Sam2Models:
    """Build SAM2 models on first use and keep them for later runs.

    ``notify`` receives short status messages (the device in use, a first
    download); the napari widget passes ``show_info``.
    """

    def __init__(self, notify: Callable[[str], None] | None = None) -> None:
        self._notify = notify or (lambda _message: None)
        self._model: Any = None
        self._mask_generators: dict[tuple[int, float, float, int, int], Any] = {}
        self._image_predictor: Any = None
        # "cuda", "mps" or "cpu" once the model is loaded; recorded with each run.
        self.device: str | None = None

    def _shared_model(self):
        """One SAM2 model for all generators and the predictor.

        Loading a model per parameter set would add about 1 GB of GPU memory
        each time the parameters change.
        """
        if self._model is None:
            from sam2.build_sam import build_sam2

            checkpoint = ensure_checkpoint(self._notify)
            self._notify(current_device_report().message())
            device = select_device()
            self._model = build_sam2(
                MODEL_CFG, str(checkpoint), device=device, apply_postprocessing=False
            )
            self.device = str(device)
        return self._model

    def mask_generator(
        self,
        points_per_side: int,
        pred_iou_thresh: float,
        stability_score_thresh: float,
        crop_n_layers: int,
        crop_n_points_downscale_factor: int,
    ):
        """SAM2AutomaticMaskGenerator for these parameters (cached)."""
        key = (
            int(points_per_side),
            float(pred_iou_thresh),
            float(stability_score_thresh),
            int(crop_n_layers),
            int(crop_n_points_downscale_factor),
        )
        if key in self._mask_generators:
            return self._mask_generators[key]

        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        mask_generator = SAM2AutomaticMaskGenerator(
            model=self._shared_model(),
            points_per_side=key[0],
            pred_iou_thresh=key[1],
            stability_score_thresh=key[2],
            crop_n_layers=key[3],
            crop_n_points_downscale_factor=key[4],
            box_nms_thresh=BOX_NMS_THRESH,
            crop_nms_thresh=CROP_NMS_THRESH,
            multimask_output=False,
        )
        self._mask_generators[key] = mask_generator
        return mask_generator

    def image_predictor(self):
        """SAM2ImagePredictor for point prompts (cached)."""
        if self._image_predictor is not None:
            return self._image_predictor

        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._image_predictor = SAM2ImagePredictor(self._shared_model())
        return self._image_predictor
