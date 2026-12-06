"""Load SAM2 models, without napari.

torch and sam2 are imported only when a model is first needed, so the rest
of the package (and the tests) work without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "sam2_repo" / "checkpoints" / "sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

# NMS thresholds passed to SAM2AutomaticMaskGenerator (not exposed in the UI).
BOX_NMS_THRESH = 0.55
CROP_NMS_THRESH = 0.55


def checkpoint_and_cfg() -> tuple[str, str]:
    """Checkpoint path and model config recorded in the export metadata."""
    return str(CHECKPOINT_PATH), MODEL_CFG


def _require_checkpoint() -> tuple[str, str]:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "SAM2 checkpoint not found. Run setup/setup_sam2.bat "
            "(or setup/setup_sam2.sh) first."
        )
    return checkpoint_and_cfg()


def _select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Sam2Models:
    """Build SAM2 models on first use and keep them for later runs.

    ``notify`` receives short status messages (for example the device in
    use); the napari widget passes ``show_info``.
    """

    def __init__(self, notify: Callable[[str], None] | None = None) -> None:
        self._notify = notify or (lambda _message: None)
        self._mask_generators: dict[tuple[int, float, float, int, int], Any] = {}
        self._image_predictor: Any = None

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
        from sam2.build_sam import build_sam2

        checkpoint, model_cfg = _require_checkpoint()
        device = _select_device()
        self._notify(f"using device for SAM2 auto: {device}")

        sam2_model = build_sam2(
            model_cfg, checkpoint, device=device, apply_postprocessing=False
        )
        mask_generator = SAM2AutomaticMaskGenerator(
            model=sam2_model,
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

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        checkpoint, model_cfg = _require_checkpoint()
        device = _select_device()
        self._notify(f"using device for SAM2 predictor: {device}")

        sam2_model = build_sam2(
            model_cfg, checkpoint, device=device, apply_postprocessing=False
        )
        self._image_predictor = SAM2ImagePredictor(sam2_model)
        return self._image_predictor
