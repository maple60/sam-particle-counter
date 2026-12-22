"""Local, text-prompted SAM 3 instance segmentation. Load only on first use."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .environment import select_device
from .i18n import tr

MODEL_ID = "facebook/sam3"
# The revision of the Transformers weights this app was tested with. A newer
# one can change the results: test it before raising this.
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
CHECKPOINT_FILENAME = "model.safetensors"
SUPPORT_FILES = (
    "config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
)


@dataclass(frozen=True)
class Sam3Params:
    prompt: str = "brown objects"
    threshold: float = 0.5
    mask_threshold: float = 0.5


def model_record() -> dict[str, str]:
    return {"model": MODEL_ID, "revision": REVISION, "checkpoint": CHECKPOINT_FILENAME}


def cached_checkpoint() -> Path | None:
    """Check all files for the pinned revision without a login or network call."""
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(MODEL_ID, CHECKPOINT_FILENAME, revision=REVISION)
    if not isinstance(cached, str):
        return None
    checkpoint = Path(cached)
    if not all((checkpoint.parent / name).is_file() for name in SUPPORT_FILES):
        return None
    return checkpoint


def login_command() -> str:
    """The Hugging Face sign-in command, run in the app folder as the manual shows."""
    return r".\.venv\Scripts\hf.exe auth login" if os.name == "nt" else "./.venv/bin/hf auth login"


def download_problem(error: OSError) -> str:
    """What to tell the user when the download failed: no access, no connection or else."""
    from huggingface_hub.errors import (
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
        RepositoryNotFoundError,
    )

    # A gated repository answers 401 without a sign-in and 403 before the approval.
    status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(error, RepositoryNotFoundError) or status in (401, 403):
        return tr("sam3.access", login=login_command())
    # Raised when the Hub cannot be reached and the files are not in the cache.
    if isinstance(error, (LocalEntryNotFoundError, OfflineModeIsEnabled)):
        return tr("sam3.offline")
    return tr("sam3.download_failed", error=error)


def checkpoint_directory() -> Path:
    """Fetch only the Transformers files, reusing the pinned HF cache even offline."""
    from huggingface_hub import hf_hub_download

    # Using a local directory also avoids Hub checks for optional files at startup.
    try:
        for filename in SUPPORT_FILES:
            hf_hub_download(MODEL_ID, filename, revision=REVISION)
        path = hf_hub_download(MODEL_ID, CHECKPOINT_FILENAME, revision=REVISION)
    except OSError as error:  # the Hub's HTTP errors are OSErrors too
        raise RuntimeError(download_problem(error)) from error
    return Path(path).parent


class Sam3Models:
    def __init__(self) -> None:
        self.device: str | None = None
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam3Model, Sam3Processor

        directory = checkpoint_directory()
        device = select_device()
        self._processor = Sam3Processor.from_pretrained(directory, local_files_only=True)
        self._model = Sam3Model.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
        ).to(device).eval()
        self.device = str(device)

    def release(self) -> None:
        self._model = self._processor = None
        self.device = None

    def predict(self, image_rgb: np.ndarray, params: Sam3Params) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from PIL import Image

        with torch.inference_mode():
            inputs = self._processor(
                images=Image.fromarray(image_rgb), text=params.prompt, return_tensors="pt"
            ).to(self.device)
            result = self._processor.post_process_instance_segmentation(
                self._model(**inputs),
                threshold=params.threshold,
                mask_threshold=params.mask_threshold,
                target_sizes=[image_rgb.shape[:2]],
            )[0]
            return result["masks"].bool().cpu().numpy(), result["scores"].cpu().numpy()
