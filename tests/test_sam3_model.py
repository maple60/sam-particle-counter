"""Text segmentation without gated weights or a GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from sam_particle_counter import sam3_model
from sam_particle_counter.sam3_model import Sam3Params
from sam_particle_counter.segmentation import Cancelled, segment


IMAGE = np.zeros((8, 12, 3), dtype=np.uint8)


def test_text_segment_assigns_overlaps_by_score_then_numbers_by_position():
    masks = np.zeros((3, 8, 12), dtype=bool)
    masks[0, 3:, 3:] = True
    masks[1, :5, :6] = True
    masks[2, 5:, 6:] = True  # hidden underneath the first mask
    scores = np.array([0.95, 0.7, 0.6])
    params = Sam3Params("seeds", 0.6, 0.35)
    calls = []

    def predict(image, options):
        assert image is IMAGE
        calls.append(options)
        return masks, scores

    models = SimpleNamespace(load=lambda: calls.append("load"), predict=predict, device="cpu")
    progress = []
    result = segment(models, IMAGE, params, progress=lambda *step: progress.append(step))
    assert calls == ["load", params]
    assert progress == [(0, 0), (0, 1), (1, 1)]
    assert result.raw_count == 3 and result.count == 2
    assert result.labels.dtype == np.int32
    assert result.labels[0, 0] == 1 and result.labels[3, 4] == 2 and result.labels[0, 9] == 0
    assert result.run_record()["sam3_params"] == {
        "prompt": "seeds", "threshold": 0.6, "mask_threshold": 0.35,
    }
    assert "sam2_params" not in result.run_record()


def test_empty_detection_has_crop_size_but_nonempty_wrong_grid_is_rejected():
    def run(n):
        models = SimpleNamespace(
            load=lambda: None, device="cpu",
            predict=lambda *_: (np.zeros((n, 3, 3)), np.ones(n)),
        )
        return segment(models, IMAGE, Sam3Params())

    assert run(0).labels.shape == (8, 12)
    with pytest.raises(ValueError, match="expected"):
        run(1)


def test_empty_prompt_does_not_load_a_model():
    with pytest.raises(ValueError, match="brown objects"):
        segment(None, IMAGE, Sam3Params("   "))


def test_cancel_during_model_loading_skips_inference():
    loaded = []
    models = SimpleNamespace(load=lambda: loaded.append(True))
    with pytest.raises(Cancelled):
        segment(models, IMAGE, Sam3Params(), is_cancelled=lambda: bool(loaded))


def test_cache_uses_pinned_transformers_weights_and_explains_denied_access(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []

    def download(repo, filename, revision):
        assert repo == "facebook/sam3"
        assert revision == sam3_model.REVISION
        calls.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert sam3_model.checkpoint_directory() == tmp_path
    assert "model.safetensors" in calls
    assert "processor_config.json" in calls
    assert not any(name.endswith(".pt") for name in calls)

    def denied(*args, **kwargs):
        raise OSError("not authorized")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", denied)
    with pytest.raises(RuntimeError, match="hf auth login"):
        sam3_model.checkpoint_directory()


def test_check_reports_only_complete_sam3_cache_without_downloading(monkeypatch, tmp_path):
    import huggingface_hub

    from sam_particle_counter import environment, sam2_model

    monkeypatch.setattr(environment, "find_nvidia_gpus", lambda: [])
    monkeypatch.setattr(
        environment, "torch_info", lambda: environment.TorchInfo("test", None, False, None, False)
    )
    monkeypatch.setattr(sam2_model, "cached_checkpoint", lambda: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("download"))

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    snapshot = tmp_path / "models--facebook--sam3" / "snapshots" / sam3_model.REVISION
    assert "not downloaded or incomplete" in environment.report_lines()[-1]
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").touch()
    assert "not downloaded or incomplete" in environment.report_lines()[-1]
    for filename in sam3_model.SUPPORT_FILES:
        (snapshot / filename).touch()
    assert str(snapshot / "model.safetensors") in environment.report_lines()[-1]
