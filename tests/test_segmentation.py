"""SAM2 runs with progress and cancel, with the generator replaced by fakes."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sam_particle_counter import segmentation
from sam_particle_counter.segmentation import AutoParams, Cancelled, count_steps, segment


def box_mask(shape, y0, x0, y1, x1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def fake_masks(shape):
    return [
        {"segmentation": box_mask(shape, 12, 18, 16, 26), "predicted_iou": 0.95},
        {"segmentation": box_mask(shape, 1, 1, 5, 5), "predicted_iou": 0.93},
        {"segmentation": box_mask(shape, 2, 2, 4, 4), "predicted_iou": 0.80},  # inside the 2nd
        {"segmentation": box_mask(shape, 1, 20, 6, 28), "predicted_iou": 0.90},
    ]


class FakePredictor:
    def __init__(self):
        self.images = 0

    def set_image(self, image):
        self.images += 1


class StepGenerator:
    """Walks through crops and point batches the way SAM2AutomaticMaskGenerator does."""

    def __init__(self, shape, points_per_side=10, crop_n_layers=1, points_per_batch=64):
        self.shape = shape
        self.crop_n_layers = crop_n_layers
        self.points_per_batch = points_per_batch
        self.point_grids = [np.zeros((points_per_side**2, 2))] * (crop_n_layers + 1)
        self.predictor = FakePredictor()
        self.batches = 0

    def _process_batch(self, points):
        self.batches += 1

    def generate(self, image):
        for layer in range(self.crop_n_layers + 1):
            for _crop in range(4**layer):
                self.predictor.set_image(image)
                points = self.point_grids[layer]
                for start in range(0, len(points), self.points_per_batch):
                    self._process_batch(points[start : start + self.points_per_batch])
        return fake_masks(self.shape)


class PlainGenerator:
    """Only has generate(), like the fakes in other tests."""

    def __init__(self, shape):
        self.shape = shape

    def generate(self, image):
        return fake_masks(self.shape)


def models_for(generator, device="cpu"):
    calls = []

    def mask_generator(**params):
        calls.append(params)
        return generator

    return SimpleNamespace(mask_generator=mask_generator, device=device, calls=calls)


IMAGE = np.zeros((20, 30, 3), dtype=np.uint8)


def test_steps_are_counted_like_sam2_crops_its_image():
    amg = pytest.importorskip("sam2.utils.amg")
    for points_per_side, layers, factor in [(56, 1, 1), (32, 0, 1), (40, 2, 2), (8, 1, 2)]:
        generator = SimpleNamespace(
            point_grids=amg.build_all_layer_point_grids(points_per_side, layers, factor),
            points_per_batch=64,
            crop_n_layers=layers,
        )
        _boxes, layer_idxs = amg.generate_crop_boxes((300, 400), layers, 512 / 1500)
        expected = sum(
            1 + math.ceil(len(generator.point_grids[layer]) / 64) for layer in layer_idxs
        )
        assert count_steps(generator) == expected


def test_default_parameters_take_250_steps():
    # 56 x 56 points in batches of 64 -> 49 batches; the whole image and 4 tiles.
    generator = StepGenerator((20, 30), points_per_side=56, crop_n_layers=1)
    assert count_steps(generator) == 5 * (1 + 49)


def test_progress_goes_from_loading_to_the_total_and_the_wrappers_are_removed():
    generator = StepGenerator((20, 30), points_per_side=10, crop_n_layers=1)
    progress = []

    result = segment(models_for(generator), IMAGE, AutoParams(), progress=lambda *a: progress.append(a))

    total = count_steps(generator)
    assert total == 5 * (1 + 2)
    assert progress[0] == (0, 0)  # loading the model
    assert progress[1] == (0, total)
    assert progress[-1] == (total, total)
    assert [done for done, _ in progress[1:]] == list(range(total + 1))
    assert generator.batches == 10 and generator.predictor.images == 5
    # The class methods are back for the next run.
    assert "_process_batch" not in vars(generator)
    assert "set_image" not in vars(generator.predictor)
    assert result.count == 3


def test_cancel_stops_between_steps():
    generator = StepGenerator((20, 30))
    progress = []

    with pytest.raises(Cancelled):
        segment(
            models_for(generator),
            IMAGE,
            AutoParams(),
            progress=lambda *a: progress.append(a),
            is_cancelled=lambda: len(progress) > 4,  # after 3 steps
        )

    assert progress[-1][0] == 3
    assert generator.predictor.images + generator.batches == 3
    assert "_process_batch" not in vars(generator)
    assert "set_image" not in vars(generator.predictor)


def test_cancel_before_the_model_has_loaded():
    with pytest.raises(Cancelled):
        segment(models_for(PlainGenerator((20, 30))), IMAGE, AutoParams(), is_cancelled=lambda: True)


def test_result_is_sorted_deduplicated_and_recorded():
    models = models_for(PlainGenerator((20, 30)), device="cuda")
    params = AutoParams(points_per_side=32, crop_n_layers=0)

    result = segment(models, IMAGE, params)

    assert models.calls == [params.generator_params()]
    assert models.calls[0]["points_per_side"] == 32
    labels = result.labels
    assert labels.shape == (20, 30) and labels.dtype == np.int32
    # Numbered top-left first; the mask inside another is gone.
    assert labels[2, 2] == 1 and labels[3, 22] == 2 and labels[13, 20] == 3
    assert (result.raw_count, result.removed_count, result.count) == (4, 1, 3)
    record = result.run_record()
    assert record["sam2_params"] == params.as_dict()
    assert record["sam2_params"]["score_key"] == "predicted_iou"
    assert record["dedup_removed_count"] == 1
    assert record["device"] == "cuda"
    assert record["run_at"]


def test_masks_too_large_are_dropped_before_deduplication():
    shape = (20, 30)
    paper = {"segmentation": np.ones(shape, dtype=bool), "predicted_iou": 0.99}
    generator = PlainGenerator(shape)
    generator.generate = lambda image: [*fake_masks(shape), paper]

    result = segment(models_for(generator), IMAGE, AutoParams())
    assert (result.large_removed_count, result.removed_count, result.count) == (1, 1, 3)
    assert result.run_record()["large_removed_count"] == 1
    assert result.run_record()["sam2_params"]["max_area_fraction"] == 0.30

    # Kept, the paper wins deduplication and every particle inside it is lost.
    kept = segment(models_for(generator), IMAGE, AutoParams(max_area_fraction=1.0))
    assert kept.large_removed_count == 0 and kept.count == 1


def test_large_masks_are_measured_by_their_area():
    small = {"segmentation": np.ones((10, 10), dtype=bool), "area": 10}
    measured = {"segmentation": np.ones((10, 10), dtype=bool)}  # 100 pixels
    kept, dropped = segmentation.masks.drop_large_masks([small, measured], max_area=50)
    assert kept == [small] and dropped == [measured]


def test_without_deduplication_every_mask_is_kept():
    result = segment(
        models_for(PlainGenerator((20, 30))), IMAGE, AutoParams(deduplicate_masks=False)
    )
    assert result.removed_count == 0
    # The small mask comes after the one around it, so it stays visible.
    assert result.count == 4


def test_parameter_names_match_the_export_columns():
    from sam_particle_counter.export import SUMMARY_PARAM_COLUMNS

    assert set(SUMMARY_PARAM_COLUMNS) <= set(AutoParams.names())
    assert segmentation.AutoParams().generator_params().keys() <= set(AutoParams.names())
