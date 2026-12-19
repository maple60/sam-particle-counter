"""Find out what SAM2 will run on (GPU or CPU) and why, without napari.

The launcher prints this at start-up, ``sam-particle-counter --check``
prints a fuller report, and the widget shows the one-line summary when a
SAM2 model is loaded.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

NVIDIA_DRIVER_URL = "https://www.nvidia.com/Download/index.aspx"


@dataclass(frozen=True)
class NvidiaGpu:
    name: str
    driver_version: str


@dataclass(frozen=True)
class TorchInfo:
    version: str
    cuda_build: str | None  # CUDA version torch was built for; None for CPU builds
    cuda_available: bool
    cuda_device_name: str | None
    mps_available: bool


@dataclass(frozen=True)
class DeviceReport:
    device: str  # "cuda", "mps" or "cpu"
    summary: str
    advice: str | None = None  # what to do to get the GPU used, if anything

    def message(self) -> str:
        return self.summary if self.advice is None else f"{self.summary} {self.advice}"


def find_nvidia_gpus(run=subprocess.run) -> list[NvidiaGpu]:
    """GPUs listed by nvidia-smi; empty when there is no NVIDIA driver or GPU."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    try:
        result = run(
            [executable, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus = []
    for line in result.stdout.splitlines():
        name, _, driver = (part.strip() for part in line.rpartition(","))
        if name:
            gpus.append(NvidiaGpu(name=name, driver_version=driver))
    return gpus


def torch_info() -> TorchInfo:
    import torch

    cuda_available = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    return TorchInfo(
        version=torch.__version__,
        cuda_build=torch.version.cuda,
        cuda_available=cuda_available,
        cuda_device_name=torch.cuda.get_device_name(0) if cuda_available else None,
        mps_available=bool(mps_backend is not None and mps_backend.is_available()),
    )


def describe_device(info: TorchInfo, nvidia_gpus: list[NvidiaGpu]) -> DeviceReport:
    """Which device SAM2 uses, and why the GPU is not used when there is one."""
    if info.cuda_available:
        return DeviceReport(
            "cuda", f"SAM2 runs on the GPU: {info.cuda_device_name} (CUDA {info.cuda_build})."
        )
    if info.mps_available:
        return DeviceReport("mps", "SAM2 runs on the Apple GPU (MPS).")
    if not nvidia_gpus:
        return DeviceReport("cpu", "No GPU found, so SAM2 runs on the CPU (slow).")

    gpu = nvidia_gpus[0]
    summary = f"An NVIDIA GPU was found ({gpu.name}), but SAM2 runs on the CPU (slow)."
    if info.cuda_build is None:
        advice = (
            "The installed PyTorch has no CUDA support. Start the app with "
            "setup/run_windows.bat or `uv run sam-particle-counter`, which "
            "install the CUDA build."
        )
    else:
        advice = (
            f"PyTorch (CUDA {info.cuda_build}) cannot use it, most likely because "
            f"the NVIDIA driver ({gpu.driver_version}) is too old. Update the "
            f"driver from {NVIDIA_DRIVER_URL} and start the app again."
        )
    return DeviceReport("cpu", summary, advice)


def current_device_report() -> DeviceReport:
    return describe_device(torch_info(), find_nvidia_gpus())


def select_device():
    """torch.device that SAM2 should use: CUDA, then Apple MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def report_lines() -> list[str]:
    """Full report for ``sam-particle-counter --check``."""
    from . import __version__, sam2_model, sam3_model

    lines = [f"SAM Particle Counter {__version__}"]
    info = torch_info()
    lines.append(f"PyTorch: {info.version} (CUDA build: {info.cuda_build or 'none'})")
    gpus = find_nvidia_gpus()
    if gpus:
        for gpu in gpus:
            lines.append(f"NVIDIA GPU: {gpu.name}, driver {gpu.driver_version}")
    else:
        lines.append("NVIDIA GPU: none found")
    report = describe_device(info, gpus)
    lines.append(report.summary)
    if report.advice:
        lines.append(report.advice)
    checkpoint = sam2_model.cached_checkpoint()
    if checkpoint is None:
        lines.append(f"SAM2 checkpoint ({sam2_model.MODEL_ID}): not downloaded yet")
    else:
        lines.append(f"SAM2 checkpoint ({sam2_model.MODEL_ID}): {checkpoint}")
    sam3 = sam3_model.cached_checkpoint()
    status = str(sam3) if sam3 else "not downloaded or incomplete (optional)"
    lines.append(f"SAM 3 checkpoint ({sam3_model.MODEL_ID}): {status}")
    return lines
