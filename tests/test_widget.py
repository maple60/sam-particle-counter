"""The napari workflow with SAM2 replaced by fakes: crop, segment, prompt, export."""

import csv
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("napari")

from sam_particle_counter.controller import METADATA_KEY  # noqa: E402

ROI_VERTICES = np.array([[5.0, 10.0], [5.0, 40.0], [25.0, 40.0], [25.0, 10.0]])
CROP_BBOX = [5, 25, 10, 40]


def box_mask(shape, y0, x0, y1, x1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


class FakeMaskGenerator:
    """Stands in for SAM2AutomaticMaskGenerator."""

    def __init__(self, shape):
        self.images = []
        self.masks = [
            {"segmentation": box_mask(shape, 12, 18, 16, 26), "predicted_iou": 0.95},
            {"segmentation": box_mask(shape, 1, 1, 5, 5), "predicted_iou": 0.93},
            {"segmentation": box_mask(shape, 2, 2, 4, 4), "predicted_iou": 0.80},  # inside the 2nd
            {"segmentation": box_mask(shape, 1, 20, 6, 28), "predicted_iou": 0.90},
        ]

    def generate(self, image):
        self.images.append(image)
        return list(self.masks)


class FakePredictor:
    """Stands in for SAM2ImagePredictor."""

    def __init__(self, shape):
        self.shape = shape
        self.calls = []

    def set_image(self, image):
        self.image = image

    def predict(self, point_coords, point_labels, multimask_output):
        self.calls.append((point_coords, point_labels, multimask_output))
        masks = np.stack(
            [
                box_mask(self.shape, 8, 12, 12, 16),
                box_mask(self.shape, 7, 11, 13, 17),
                box_mask(self.shape, 6, 10, 14, 18),
            ]
        ).astype(np.float32)
        return masks, np.array([0.7, 0.9, 0.8]), None


@pytest.fixture
def napari_app():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def flow(napari_app, monkeypatch, tmp_path):
    from napari.components import ViewerModel

    from sam_particle_counter._widget import ParticleCounterWidget

    monkeypatch.chdir(tmp_path)  # keep the default ./outputs out of the repository
    viewer = ViewerModel()
    widget = ParticleCounterWidget(viewer)
    source = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    image_layer = viewer.add_image(source, name="sample")
    napari_app.processEvents()
    try:
        yield SimpleNamespace(
            app=napari_app,
            viewer=viewer,
            widget=widget,
            controller=widget.controller,
            source=source,
            image_layer=image_layer,
        )
    finally:
        widget.close()
        napari_app.processEvents()


def crop(flow):
    roi_layer = flow.viewer.layers["sample_ROI"]
    roi_layer.add(ROI_VERTICES, shape_type="rectangle")
    flow.viewer.layers.selection.active = roi_layer
    flow.controller.crop_to_roi_widget()
    return flow.viewer.layers["sample_cropped"]


def run_auto(flow, monkeypatch, cropped, **params):
    generator = FakeMaskGenerator(cropped.data.shape[:2])
    monkeypatch.setattr(flow.controller.sam2_models, "mask_generator", lambda **_: generator)
    flow.viewer.layers.selection.active = cropped
    flow.controller.run_sam2_auto_on_active_widget(**params)
    return generator


def test_adding_an_image_creates_the_roi_layer(flow):
    roi_layer = flow.viewer.layers["sample_ROI"]
    assert flow.viewer.layers.selection.active is roi_layer
    assert roi_layer.mode == "add_rectangle"


def test_widget_opened_after_the_image_still_creates_the_roi_layer(napari_app):
    from napari.components import ViewerModel

    from sam_particle_counter._widget import ParticleCounterWidget

    viewer = ViewerModel()
    viewer.add_image(np.zeros((10, 10, 3), dtype=np.uint8), name="early")
    widget = ParticleCounterWidget(viewer)
    try:
        assert "early_ROI" in viewer.layers
    finally:
        widget.close()


def test_crop_records_the_box(flow):
    cropped = crop(flow)
    assert np.array_equal(cropped.data, flow.source[5:25, 10:40])
    assert cropped.metadata[METADATA_KEY]["crop_bbox_yx"] == CROP_BBOX


def test_crop_without_a_selected_layer_does_nothing(flow):
    flow.viewer.layers.selection.clear()
    flow.controller.crop_to_roi_widget()
    assert "sample_cropped" not in flow.viewer.layers


def test_auto_segmentation_adds_deduplicated_labels(flow, monkeypatch):
    cropped = crop(flow)
    generator = run_auto(flow, monkeypatch, cropped, output_mode="both")

    assert np.array_equal(generator.images[0], flow.source[5:25, 10:40])
    labels = flow.viewer.layers["sample_cropped_sam2_auto_labels"]
    original = flow.viewer.layers["sample_cropped_sam2_auto_labels_original"]
    # 4 masks, one inside another -> 3 labels, numbered top-left first.
    assert int(labels.data.max()) == 3
    assert labels.data[2, 2] == 1 and labels.data[3, 22] == 2 and labels.data[13, 20] == 3
    assert np.array_equal(original.data, labels.data)
    assert not original.editable
    payload = labels.metadata[METADATA_KEY]
    assert payload["dedup_removed_count"] == 1
    assert payload["sam2_params"]["points_per_side"] == 56
    assert "sample_cropped_sam2_auto" in flow.viewer.layers  # shapes output
    assert len(flow.viewer.layers["sample_cropped_sam2_auto_ids"].data) == 3


def test_point_prompt_adds_polygons(flow, monkeypatch):
    cropped = crop(flow)
    predictor = FakePredictor(cropped.data.shape[:2])
    monkeypatch.setattr(flow.controller.sam2_models, "image_predictor", lambda: predictor)
    flow.viewer.layers.selection.active = cropped
    flow.controller.create_prompt_points_layer_widget()
    flow.viewer.layers["sample_cropped_prompts_fg"].add([[10.0, 14.0]])
    flow.viewer.layers["sample_cropped_prompts_bg"].add([[1.0, 1.0]])

    flow.controller.run_sam2_point_prompt_widget()

    coords, point_labels, multimask = predictor.calls[0]
    assert coords.tolist() == [[14.0, 10.0], [1.0, 1.0]]  # (x, y)
    assert point_labels.tolist() == [1, 0]
    assert multimask is True
    shapes = flow.viewer.layers["sample_cropped_sam2_points"]
    assert len(shapes.data) == 3
    assert shapes.metadata[METADATA_KEY]["best_score"] == pytest.approx(0.9)


def test_export_writes_fixed_labels(flow, monkeypatch, tmp_path):
    cropped = crop(flow)
    run_auto(flow, monkeypatch, cropped)
    labels = flow.viewer.layers["sample_cropped_sam2_auto_labels"]
    labels.data = np.where(labels.data == 2, 0, labels.data)  # a manual fix
    flow.viewer.layers.selection.active = labels

    flow.controller.export_segmentation_artifacts_widget(output_dir=tmp_path / "out")

    export_dir = tmp_path / "out" / "sample"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["particle_counts.csv", "sample"]
    metadata = yaml.safe_load((export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["roi"]["bbox_yx"] == CROP_BBOX
    assert metadata["input"]["path"] is None  # added from an array, not opened from a file
    assert metadata["counts"]["sam2_raw_count_before_dedup"] == 4
    assert metadata["counts"]["sam2_after_dedup_count"] == 3
    assert metadata["counts"]["final_count"] == 2
    assert metadata["layers_used"] == {
        "sam2_layer": "sample_cropped_sam2_auto_labels_original",
        "final_layer": "sample_cropped_sam2_auto_labels",
    }
    assert metadata["sam2"]["auto_params"]["output_mode"] == "labels"
    assert metadata["sam2"]["model"] == "facebook/sam2.1-hiera-large"
    assert metadata["sam2"]["run_at"]

    assert int(np.load(export_dir / "sam2_labels.npy").max()) == 3
    with (export_dir / "final_blobs.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["id"] for row in rows] == ["1", "3"]
    # Global coordinates are in the source image: crop offset x=10, y=5.
    assert float(rows[0]["centroid_global_x"]) == pytest.approx(float(rows[0]["centroid_x"]) + 10)
    assert float(rows[0]["centroid_global_y"]) == pytest.approx(float(rows[0]["centroid_y"]) + 5)


@pytest.fixture
def from_file(napari_app, monkeypatch, tmp_path):
    """The workflow on an image opened from a file, exported once with a manual fix."""
    from napari.components import ViewerModel
    from napari.plugins import _initialize_plugins

    import sam_particle_counter.controller as controller_module
    from sam_particle_counter._widget import ParticleCounterWidget

    _initialize_plugins()  # napari.Viewer does this; the built-in image reader needs it
    monkeypatch.chdir(tmp_path)
    warnings = []
    monkeypatch.setattr(controller_module, "show_warning", warnings.append)
    monkeypatch.setattr(
        controller_module.QMessageBox,
        "question",
        lambda *a: controller_module.QMessageBox.StandardButton.Ok,
    )
    source = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    image = tmp_path / "images" / "sample.png"
    image.parent.mkdir()
    cv2.imwrite(str(image), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))

    viewer = ViewerModel()
    widget = ParticleCounterWidget(viewer)
    viewer.open(str(image), plugin="napari")
    napari_app.processEvents()
    flow = SimpleNamespace(
        app=napari_app,
        viewer=viewer,
        widget=widget,
        controller=widget.controller,
        source=source,
        image=image,
        warnings=warnings,
        out=tmp_path / "out",
    )
    run_auto(flow, monkeypatch, crop(flow))
    labels = viewer.layers["sample_cropped_sam2_auto_labels"]
    labels.data = np.where(labels.data == 2, 0, labels.data)  # a manual fix
    viewer.layers.selection.active = labels
    flow.controller.export_segmentation_artifacts_widget(output_dir=flow.out)
    flow.export_dir = flow.out / "sample"
    try:
        yield flow
    finally:
        widget.close()
        napari_app.processEvents()


def test_export_records_the_source_file(from_file):
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["input"]["path"] == str(from_file.image.resolve())
    assert len(metadata["input"]["sha256"]) == 64


def test_reopened_analysis_can_be_edited_and_exported_again(from_file):
    from_file.controller.reopen_exported_analysis_widget(export_folder=from_file.export_dir)
    from_file.app.processEvents()

    layers = from_file.viewer.layers
    assert layers.selection.active is layers["sample_cropped_sam2_auto_labels"]
    assert [layer.name for layer in layers] == [
        "sample",
        "sample_ROI",
        "sample_cropped",
        "sample_cropped_sam2_auto_labels",
        "sample_cropped_sam2_auto_labels_original",
        "sample_cropped_sam2_auto_ids",
    ]
    assert np.array_equal(layers["sample"].data, from_file.source)
    assert np.array_equal(layers["sample_cropped"].data, from_file.source[5:25, 10:40])
    assert layers["sample_cropped"].metadata[METADATA_KEY]["crop_bbox_yx"] == CROP_BBOX
    np.testing.assert_allclose(layers["sample_ROI"].data[-1], ROI_VERTICES[[0, 1, 2, 3]])
    final = layers["sample_cropped_sam2_auto_labels"]
    original = layers["sample_cropped_sam2_auto_labels_original"]
    assert sorted(np.unique(final.data)) == [0, 1, 3]  # the manual fix is kept
    assert sorted(np.unique(original.data)) == [0, 1, 2, 3]
    assert not original.editable
    assert final.metadata[METADATA_KEY]["dedup_removed_count"] == 1
    assert from_file.controller.export_segmentation_artifacts_widget.output_dir.value == from_file.out
    assert from_file.warnings == []

    # Another fix, then export again: the same folder is overwritten.
    final.data = np.where(final.data == 3, 0, final.data)
    from_file.viewer.layers.selection.active = final
    from_file.controller.export_segmentation_artifacts_widget()
    assert sorted(p.name for p in from_file.out.iterdir()) == ["particle_counts.csv", "sample"]
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["counts"]["final_count"] == 1
    assert metadata["counts"]["sam2_after_dedup_count"] == 3
    assert metadata["counts"]["dedup_removed_count"] == 1
    assert metadata["sam2"]["auto_params"]["points_per_side"] == 56
    with (from_file.out / "particle_counts.csv").open(encoding="utf-8-sig") as f:
        (row,) = list(csv.DictReader(f))
    assert row["final_count"] == "1"


def test_reviewed_mark_is_kept_and_feeds_the_ml_dataset(from_file):
    import json

    export_widget = from_file.controller.export_segmentation_artifacts_widget
    assert export_widget.reviewed.value is False
    from_file.controller.build_ml_dataset_widget(exports_dir=from_file.out)
    assert "No usable reviewed exports" in from_file.warnings[-1]

    export_widget(output_dir=from_file.out, reviewed=True)
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["reviewed"] is True
    with (from_file.out / "particle_counts.csv").open(encoding="utf-8-sig") as f:
        (row,) = list(csv.DictReader(f))
    assert row["reviewed"] == "True"

    export_widget.reviewed.value = False
    assert from_file.controller.reopen_export(from_file.export_dir)
    assert export_widget.reviewed.value is True

    from_file.controller.build_ml_dataset_widget(exports_dir=from_file.out)
    coco = json.loads((from_file.out / "ml_dataset" / "annotations.json").read_text(encoding="utf-8"))
    assert [image["file_name"] for image in coco["images"]] == ["sample.png"]
    assert [a["label_id"] for a in coco["annotations"]] == [1, 3]  # label 2 was erased by hand


def test_reopening_asks_for_a_moved_image_and_checks_it(from_file, monkeypatch, tmp_path):
    moved = tmp_path / "moved.png"
    from_file.image.rename(moved)
    asked = []

    def pick(analysis):
        asked.append(analysis.image_name)
        return pick.answer

    monkeypatch.setattr(from_file.controller, "_ask_for_source_image", pick)

    pick.answer = None  # canceled
    assert not from_file.controller.reopen_export(from_file.export_dir)
    pick.answer = tmp_path / "images" / "unrelated.png"
    cv2.imwrite(str(pick.answer), np.zeros((40, 50, 3), dtype=np.uint8))
    assert not from_file.controller.reopen_export(from_file.export_dir)
    assert "SHA-256" in from_file.warnings[-1]
    assert "sample_cropped" in from_file.viewer.layers  # nothing was replaced

    pick.answer = moved
    assert from_file.controller.reopen_export(from_file.export_dir)
    assert asked == ["sample", "sample", "sample"]
    assert np.array_equal(from_file.viewer.layers["sample"].data, from_file.source)


def test_reopening_an_old_export_explains_why_it_cannot(from_file, tmp_path):
    old = tmp_path / "sample_20260421T094932Z"
    old.mkdir()
    (old / "run_metadata.json").write_text("{}", encoding="utf-8")
    assert not from_file.controller.reopen_export(old)
    assert "older version" in from_file.warnings[-1]


@pytest.mark.parametrize("confirm", [True, False])
def test_delete_all_layers_asks_first(flow, monkeypatch, confirm):
    from qtpy.QtWidgets import QMessageBox

    import sam_particle_counter.controller as controller_module

    answer = QMessageBox.StandardButton.Ok if confirm else QMessageBox.StandardButton.Cancel
    asked = []

    def fake_question(parent, *args):
        asked.append(parent)
        return answer

    monkeypatch.setattr(controller_module.QMessageBox, "question", fake_question)
    crop(flow)
    flow.controller.clear_current_image_layers_widget()

    assert asked == [flow.widget]
    if not confirm:
        assert "sample_cropped" in flow.viewer.layers
        return
    assert len(flow.viewer.layers) == 0
    # The next image gets its ROI layer again.
    flow.viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), name="next")
    assert "next_ROI" in flow.viewer.layers


def test_plugin_manifest_points_to_the_widget():
    from npe2 import PluginManifest

    manifest = PluginManifest.from_distribution("sam-particle-counter")
    (command,) = manifest.contributions.commands
    assert command.python_name == "sam_particle_counter._widget:ParticleCounterWidget"
    assert manifest.contributions.widgets[0].command == command.id
