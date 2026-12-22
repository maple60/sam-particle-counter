import subprocess

import pytest

from sam_particle_counter import environment
from sam_particle_counter.environment import NvidiaGpu, TorchInfo, describe_device

GPU = NvidiaGpu(name="NVIDIA GeForce RTX 4060 Ti", driver_version="610.88")


def info(cuda_build="12.8", cuda_available=False, mps_available=False):
    return TorchInfo(
        version="2.10.0+cu128",
        cuda_build=cuda_build,
        cuda_available=cuda_available,
        cuda_device_name=GPU.name if cuda_available else None,
        mps_available=mps_available,
    )


def test_cuda_is_reported_with_the_gpu_name():
    report = describe_device(info(cuda_available=True), [GPU])
    assert report.device == "cuda"
    assert GPU.name in report.summary and report.advice is None


def test_apple_gpu():
    report = describe_device(info(cuda_build=None, mps_available=True), [])
    assert report.device == "mps" and report.advice is None


def test_no_gpu_runs_on_the_cpu_without_advice():
    report = describe_device(info(), [])
    assert report.device == "cpu" and report.advice is None


def test_old_driver_is_named_as_the_likely_cause():
    report = describe_device(info(), [GPU])
    assert report.device == "cpu"
    assert "driver (610.88)" in report.advice
    assert environment.NVIDIA_DRIVER_URL in report.advice
    assert report.message().startswith(report.summary)


def test_cpu_build_of_pytorch_is_named_as_the_cause():
    report = describe_device(info(cuda_build=None), [GPU])
    assert "no CUDA support" in report.advice


def fake_run(stdout, returncode=0):
    def run(*args, **kwargs):
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr="")

    return run


def test_nvidia_smi_output_is_parsed(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _name: "nvidia-smi")
    output = "NVIDIA GeForce RTX 4060 Ti, 610.88\nNVIDIA A100, 610.88\n"
    gpus = environment.find_nvidia_gpus(run=fake_run(output))
    assert gpus == [GPU, NvidiaGpu("NVIDIA A100", "610.88")]


def test_no_nvidia_smi_means_no_gpu(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _name: None)
    assert environment.find_nvidia_gpus() == []


@pytest.mark.parametrize(
    "run",
    [
        fake_run("", returncode=9),
        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("nvidia-smi", 15)),
    ],
)
def test_failing_nvidia_smi_means_no_gpu(monkeypatch, run):
    monkeypatch.setattr(environment.shutil, "which", lambda _name: "nvidia-smi")
    assert environment.find_nvidia_gpus(run=run) == []
