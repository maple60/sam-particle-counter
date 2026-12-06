from pathlib import Path

import pytest

from sam_particle_counter import sam2_model
from sam_particle_counter.environment import DeviceReport


@pytest.fixture
def no_local_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(sam2_model, "LEGACY_CHECKPOINT", tmp_path / "missing.pt")
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)


def test_metadata_names_the_model_not_a_local_path():
    assert sam2_model.model_record() == {
        "model": "facebook/sam2.1-hiera-large",
        "checkpoint": "sam2.1_hiera_large.pt",
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
    }


def test_checkpoint_from_the_old_setup_folder_is_reused(monkeypatch, tmp_path):
    legacy = tmp_path / "sam2.1_hiera_large.pt"
    legacy.write_bytes(b"x")
    monkeypatch.setattr(sam2_model, "LEGACY_CHECKPOINT", legacy)
    assert sam2_model.ensure_checkpoint() == legacy


def test_checkpoint_in_the_hugging_face_cache_is_used(monkeypatch, tmp_path):
    import huggingface_hub

    cached = tmp_path / "cached.pt"
    monkeypatch.setattr(sam2_model, "LEGACY_CHECKPOINT", tmp_path / "missing.pt")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached))
    assert sam2_model.cached_checkpoint() == cached


def test_missing_checkpoint_is_downloaded_once_with_a_message(monkeypatch, no_local_checkpoint):
    import huggingface_hub

    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        return "/cache/sam2.1_hiera_large.pt"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    messages = []
    path = sam2_model.ensure_checkpoint(messages.append)
    assert path == Path("/cache/sam2.1_hiera_large.pt")
    assert calls == [("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt")]
    assert "only once" in messages[0]


def test_one_model_is_shared_by_all_parameter_sets(monkeypatch):
    pytest.importorskip("sam2")
    import sam2.automatic_mask_generator
    import sam2.build_sam
    import sam2.sam2_image_predictor

    builds = []
    monkeypatch.setattr(
        sam2.build_sam, "build_sam2", lambda *a, **k: builds.append((a, k)) or object()
    )

    class FakeGenerator:
        def __init__(self, model, **params):
            self.model = model
            self.params = params

    class FakePredictor:
        def __init__(self, model):
            self.model = model

    monkeypatch.setattr(sam2.automatic_mask_generator, "SAM2AutomaticMaskGenerator", FakeGenerator)
    monkeypatch.setattr(sam2.sam2_image_predictor, "SAM2ImagePredictor", FakePredictor)
    monkeypatch.setattr(sam2_model, "ensure_checkpoint", lambda notify=None: Path("ckpt.pt"))
    monkeypatch.setattr(sam2_model, "select_device", lambda: "cpu")
    monkeypatch.setattr(
        sam2_model, "current_device_report", lambda: DeviceReport("cpu", "On the CPU.")
    )

    messages = []
    models = sam2_model.Sam2Models(notify=messages.append)
    first = models.mask_generator(56, 0.84, 0.9, 1, 1)
    again = models.mask_generator(56, 0.84, 0.9, 1, 1)
    other = models.mask_generator(32, 0.8, 0.9, 0, 1)
    predictor = models.image_predictor()

    assert first is again and first is not other
    assert len(builds) == 1
    assert first.model is other.model is predictor.model
    assert builds[0][0] == (sam2_model.MODEL_CFG, "ckpt.pt")
    assert builds[0][1] == {"device": "cpu", "apply_postprocessing": False}
    assert first.params["points_per_side"] == 56 and other.params["crop_n_layers"] == 0
    assert messages == ["On the CPU."]
    assert models.device == "cpu"
