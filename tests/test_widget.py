"""The panel and its workflow with SAM2 replaced by fakes: crop, segment, fix, export, reopen."""

import csv
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("napari")

from sam_particle_counter.controller import METADATA_KEY, Stage  # noqa: E402

ROI_VERTICES = np.array([[5.0, 10.0], [5.0, 40.0], [25.0, 40.0], [25.0, 10.0]])
CROP_BBOX = [5, 25, 10, 40]


def box_mask(shape, y0, x0, y1, x1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


class FakeMaskGenerator:
    """Stands in for SAM2AutomaticMaskGenerator (no progress steps)."""

    def __init__(self, shape):
        self.images = []
        self.masks = [
            {"segmentation": box_mask(shape, 12, 18, 16, 26), "predicted_iou": 0.95},
            {"segmentation": box_mask(shape, 1, 1, 5, 5), "predicted_iou": 0.93},
            {"segmentation": box_mask(shape, 2, 2, 4, 4), "predicted_iou": 0.80},  # inside the 2nd
            {"segmentation": box_mask(shape, 1, 20, 6, 28), "predicted_iou": 0.90},
            # The paper: the whole crop, with the best score. Unless it is dropped
            # first as too large, deduplication would remove every particle in it.
            {"segmentation": np.ones(shape, dtype=bool), "predicted_iou": 0.99},
        ]

    def generate(self, image):
        self.images.append(image)
        return list(self.masks)


class GatedGenerator(FakeMaskGenerator):
    """Has SAM2's steps; each batch waits until the test opens the gate."""

    def __init__(self, shape):
        super().__init__(shape)
        self.crop_n_layers = 0
        self.points_per_batch = 64
        self.point_grids = [np.zeros((256, 2))]  # 4 batches
        self.predictor = SimpleNamespace(set_image=lambda image: None)
        self.gate = threading.Event()

    def _process_batch(self, points):
        assert self.gate.wait(10)

    def generate(self, image):
        self.predictor.set_image(image)
        for _ in range(4):
            self._process_batch(None)
        return super().generate(image)


@pytest.fixture
def napari_app():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def wait_until(app, condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        app.processEvents()
        time.sleep(0.01)


def make_flow(napari_app, monkeypatch, tmp_path, viewer):
    import sam_particle_counter.controller as controller_module
    from sam_particle_counter._widget import ParticleCounterWidget

    monkeypatch.chdir(tmp_path)  # keep the default ./outputs out of the repository
    warnings, infos, questions = [], [], []
    monkeypatch.setattr(controller_module, "show_warning", warnings.append)
    monkeypatch.setattr(controller_module, "show_info", infos.append)
    settings_file = tmp_path / "settings.yaml"  # not the user's own
    widget = ParticleCounterWidget(viewer, settings_path=settings_file)
    flow = SimpleNamespace(
        app=napari_app,
        viewer=viewer,
        widget=widget,
        settings_file=settings_file,
        controls=widget.controls,
        controller=widget.controller,
        warnings=warnings,
        infos=infos,
        questions=questions,
        answer=True,
    )

    def confirm(title, text):
        questions.append(title)
        return flow.answer

    monkeypatch.setattr(widget.controller, "confirm", confirm)
    return flow


@pytest.fixture
def flow(napari_app, monkeypatch, tmp_path):
    from napari.components import ViewerModel

    flow = make_flow(napari_app, monkeypatch, tmp_path, ViewerModel())
    flow.source = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    flow.image_layer = flow.viewer.add_image(flow.source, name="sample")
    napari_app.processEvents()
    try:
        yield flow
    finally:
        try:
            flow.widget.close()
        except RuntimeError:  # the test deleted the panel
            pass
        napari_app.processEvents()


def crop(flow):
    roi_layer = flow.viewer.layers["sample_ROI"]
    roi_layer.add(ROI_VERTICES, shape_type="rectangle")
    flow.viewer.layers.selection.active = flow.image_layer  # the ROI need not be selected
    return flow.controller.crop_to_roi()


def use_generator(flow, monkeypatch, generator):
    monkeypatch.setattr(flow.controller.sam2_models, "mask_generator", lambda **_: generator)
    return generator


def run_auto(flow, monkeypatch, cropped, **params):
    from sam_particle_counter.segmentation import AutoParams

    generator = use_generator(flow, monkeypatch, FakeMaskGenerator(cropped.data.shape[:2]))
    flow.controller.run_segmentation(AutoParams(**params))
    return generator


def labels_of(flow):
    return flow.viewer.layers["sample_cropped_sam2_auto_labels"]


# --- 1. Image and 2. ROI ------------------------------------------------------


def test_adding_an_image_creates_the_roi_layer_ready_for_drawing(flow):
    roi_layer = flow.viewer.layers["sample_ROI"]
    assert flow.viewer.layers.selection.active is roi_layer
    assert roi_layer.mode == "add_rectangle"
    assert flow.controller.stage() == Stage.IMAGE


def test_panel_opened_after_the_image_still_uses_it(napari_app, tmp_path):
    from napari.components import ViewerModel

    from sam_particle_counter._widget import ParticleCounterWidget

    viewer = ViewerModel()
    viewer.add_image(np.zeros((10, 10, 3), dtype=np.uint8), name="early")
    widget = ParticleCounterWidget(viewer, settings_path=tmp_path / "settings.yaml")
    try:
        assert "early_ROI" in viewer.layers
        assert widget.controller.names.image == "early"
    finally:
        widget.close()


def test_crop_lines_up_with_the_image_and_records_the_box(flow):
    cropped = crop(flow)
    assert np.array_equal(cropped.data, flow.source[5:25, 10:40])
    assert tuple(cropped.translate) == (5, 10)
    assert cropped.metadata[METADATA_KEY]["crop_bbox_yx"] == CROP_BBOX
    assert flow.controller.crop_bbox() == CROP_BBOX
    assert flow.controller.stage() == Stage.CROPPED


def test_crop_without_a_rectangle_explains_what_to_do(flow):
    assert flow.controller.crop_to_roi() is None
    assert "sample_cropped" not in flow.viewer.layers
    assert flow.warnings == ["Draw a rectangle on sample_ROI first."]


def test_cropping_again_asks_before_discarding_the_labels(flow, monkeypatch):
    run_auto(flow, monkeypatch, crop(flow))
    flow.viewer.layers["sample_ROI"].add(ROI_VERTICES + 2, shape_type="rectangle")

    flow.answer = False
    assert flow.controller.crop_to_roi() is None
    assert "sample_cropped_sam2_auto_labels" in flow.viewer.layers

    flow.answer = True
    cropped = flow.controller.crop_to_roi()
    assert flow.questions == ["Crop again", "Crop again"]
    assert cropped.metadata[METADATA_KEY]["crop_bbox_yx"] == [7, 27, 12, 42]
    names = [layer.name for layer in flow.viewer.layers]
    assert names == ["sample", "sample_ROI", "sample_cropped"]


def test_another_image_does_not_replace_the_current_one(flow):
    flow.viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), name="other")
    assert flow.controller.names.image == "sample"
    assert "other_ROI" not in flow.viewer.layers
    assert "Close Image first" in flow.infos[-1]


def test_after_the_image_is_deleted_the_next_one_is_used(flow):
    flow.viewer.layers.remove("sample")
    assert flow.controller.stage() == Stage.NO_IMAGE
    flow.viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), name="next")
    assert flow.controller.names.image == "next"
    assert "next_ROI" in flow.viewer.layers


@pytest.mark.parametrize("confirm", [True, False])
def test_close_image_asks_first(flow, confirm):
    crop(flow)
    flow.answer = confirm
    assert flow.controller.close_image() is confirm
    assert flow.questions == ["Close image"]
    if not confirm:
        assert "sample_cropped" in flow.viewer.layers
        return
    assert len(flow.viewer.layers) == 0
    assert flow.controller.stage() == Stage.NO_IMAGE
    # The next image gets its ROI layer again.
    flow.viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), name="next")
    assert "next_ROI" in flow.viewer.layers


# --- 3. SAM2 ------------------------------------------------------------------


def test_auto_segmentation_adds_deduplicated_labels(flow, monkeypatch):
    cropped = crop(flow)
    generator = run_auto(flow, monkeypatch, cropped)

    assert np.array_equal(generator.images[0], flow.source[5:25, 10:40])
    labels = labels_of(flow)
    original = flow.viewer.layers["sample_cropped_sam2_auto_labels_original"]
    # 4 masks, one inside another -> 3 labels, numbered top-left first.
    assert int(labels.data.max()) == 3
    assert labels.data[2, 2] == 1 and labels.data[3, 22] == 2 and labels.data[13, 20] == 3
    assert np.array_equal(original.data, labels.data)
    assert not original.editable and not original.visible
    assert tuple(labels.translate) == tuple(original.translate) == (5, 10)
    assert labels.selected_label == 4  # ready for a new particle
    payload = labels.metadata[METADATA_KEY]
    assert payload["dedup_removed_count"] == 1
    assert payload["sam2_params"]["points_per_side"] == 56
    ids = flow.viewer.layers["sample_cropped_sam2_auto_ids"]
    assert ids.features["id"].tolist() == ["1", "2", "3"]
    assert flow.viewer.layers.selection.active is labels
    assert flow.controller.particle_counts() == (3, 3)


def test_running_again_asks_before_discarding_fixes(flow, monkeypatch):
    run_auto(flow, monkeypatch, crop(flow))
    labels = labels_of(flow)
    labels.data = np.where(labels.data == 2, 0, labels.data)

    flow.answer = False
    assert flow.controller.run_segmentation() is None
    assert labels_of(flow) is labels and labels.data.max() == 3
    assert flow.controller.particle_counts() == (2, 3)

    flow.answer = True
    assert flow.controller.run_segmentation() is not None
    assert flow.questions == ["Run SAM2 again", "Run SAM2 again"]
    assert flow.controller.particle_counts() == (3, 3)


def test_sam2_runs_in_the_background_with_progress(flow, monkeypatch):
    import sam_particle_counter._widget as widget_module

    shown = []
    monkeypatch.setattr(widget_module, "show_info", shown.append)
    cropped = crop(flow)
    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))
    controls = flow.controls

    assert flow.widget.run_sam2()
    wait_until(flow.app, lambda: flow.widget._job.total == 5)
    # While it runs, only Cancel can be pressed and the panel shows how far it is.
    assert not controls.run_button.isEnabled()
    assert not controls.crop_button.isEnabled()
    assert not controls.open_image_button.isEnabled()
    assert not controls.cancel_button.isHidden() and controls.cancel_button.isEnabled()
    assert not controls.progress_bar.isHidden()
    assert controls.progress_bar.maximum() == 5
    assert controls.progress_label.text().startswith("Finding particles... 0:0")
    assert not flow.widget.run_sam2()  # already running

    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    assert int(labels_of(flow).data.max()) == 3
    assert controls.progress_bar.isHidden() and controls.cancel_button.isHidden()
    assert controls.progress_label.text().startswith("3 particles found in 0:0")
    assert controls.progress_label.text().endswith(
        "Masks removed as too large: 1; as duplicates: 1."
    )
    # Also as a notification: section 3 closes when the labels arrive.
    assert shown[-1] == controls.progress_label.text()
    assert controls.run_button.isEnabled()
    assert flow.warnings == []


def test_canceling_sam2_keeps_what_was_there(flow, monkeypatch):
    cropped = crop(flow)
    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))

    flow.widget.run_sam2()
    wait_until(flow.app, lambda: flow.widget._job.total == 5)
    flow.controls.cancel_button.click()
    assert flow.controls.progress_label.text() == "Stopping..."
    assert not flow.controls.cancel_button.isEnabled()
    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    assert "sample_cropped_sam2_auto_labels" not in flow.viewer.layers
    assert flow.controls.progress_label.text() == "Canceled."
    assert "_process_batch" not in vars(generator)
    assert flow.warnings == []


def test_sam2_errors_are_shown(flow, monkeypatch):
    import sam_particle_counter._widget as widget_module

    crop(flow)
    shown = []
    monkeypatch.setattr(widget_module, "show_warning", shown.append)

    def broken(**_):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(flow.controller.sam2_models, "mask_generator", broken)
    flow.widget.run_sam2()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    assert shown == ["SAM2 failed: CUDA out of memory"]
    assert flow.controls.progress_label.text() == "SAM2 stopped with an error."
    assert flow.controls.run_button.isEnabled()


@pytest.mark.parametrize("cancel", [False, True])
def test_labels_cannot_be_edited_while_sam2_runs_again(flow, monkeypatch, cancel):
    cropped = crop(flow)
    run_auto(flow, monkeypatch, cropped)
    labels = labels_of(flow)
    labels.mode = "paint"
    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))

    flow.widget.run_sam2()
    wait_until(flow.app, lambda: flow.widget._job.total == 5)
    # A brush stroke now would be lost when the new result replaces the labels.
    assert not labels.editable and labels.mode == "pan_zoom"
    assert flow.controls.fix_hint.text().startswith("Editing is paused while SAM2 runs.")
    if cancel:
        flow.controls.cancel_button.click()
    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    if cancel:
        assert labels_of(flow) is labels
    else:
        assert labels_of(flow) is not labels
    assert labels_of(flow).editable
    assert flow.controls.fix_hint.text().startswith(
        "Choose a tool, then fix the sample_cropped_sam2_auto_labels layer"
    )


def test_closing_the_panel_while_sam2_runs_unlocks_the_labels(flow, monkeypatch):
    cropped = crop(flow)
    run_auto(flow, monkeypatch, cropped)
    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))
    flow.widget.run_sam2()
    wait_until(flow.app, lambda: flow.widget._job.total == 5)
    assert not labels_of(flow).editable
    job = flow.widget._job

    from qtpy.QtCore import QCoreApplication, QEvent

    flow.widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert job.cancel.is_set()
    assert labels_of(flow).editable
    generator.gate.set()
    job.thread.join(10)
    assert not job.thread.is_alive()


def test_a_result_for_a_closed_image_is_not_used(flow, monkeypatch):
    cropped = crop(flow)
    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))
    flow.widget.run_sam2()
    wait_until(flow.app, lambda: flow.widget._job.total == 5)
    flow.viewer.layers.clear()  # e.g. deleted in napari's layer list
    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    assert len(flow.viewer.layers) == 0
    assert "closed or cropped again" in flow.warnings[-1]


# --- The panel follows the workflow ---------------------------------------------


def test_panel_enables_and_opens_the_next_step(flow, monkeypatch):
    controls, sections = flow.controls, flow.controls.sections

    def opened():
        return [key for key, section in sections.items() if section.is_expanded()]

    flow.widget.refresh()
    assert opened() == ["roi"]
    assert controls.crop_button.isEnabled() and not controls.run_button.isEnabled()
    assert not controls.export_button.isEnabled()
    assert controls.image_label.text() == "sample (50 × 40 px)"
    assert "sample_ROI" in controls.roi_hint.text()

    cropped = crop(flow)
    flow.widget.refresh()
    assert opened() == ["segment"]
    assert controls.run_button.isEnabled() and not controls.export_button.isEnabled()

    run_auto(flow, monkeypatch, cropped)
    flow.widget.refresh()
    assert opened() == ["fix", "export"]
    assert controls.export_button.isEnabled()
    assert controls.count_label.text() == "Particles: 3 (SAM2 found 3)"
    assert "sample_cropped_sam2_auto_labels" in controls.fix_hint.text()

    # A fix by hand updates the count, soon after (not on every pixel).
    labels = labels_of(flow)
    labels.data = np.where(labels.data == 2, 0, labels.data)
    wait_until(flow.app, lambda: controls.count_label.text() == "Particles: 2 (SAM2 found 3)")
    assert opened() == ["fix", "export"]  # sections stay as the user left them


# --- 4. Fix by hand ----------------------------------------------------------------


@pytest.fixture
def fixing(flow, monkeypatch):
    """The flow after SAM2, with the panel refreshed."""
    run_auto(flow, monkeypatch, crop(flow))
    flow.widget.refresh()
    flow.labels = labels_of(flow)
    return flow


def ids_shown(flow):
    return flow.viewer.layers["sample_cropped_sam2_auto_ids"].features["id"].tolist()


def test_fix_tools_wait_for_labels(flow):
    flow.widget.refresh()
    controls = flow.controls
    for widget in (*controls.tool_buttons.values(), controls.new_particle_button, controls.undo_button):
        assert not widget.isEnabled()


def test_tool_buttons_set_the_mode_and_follow_napari(fixing):
    controls, labels = fixing.controls, fixing.labels
    assert all(button.isEnabled() for button in controls.tool_buttons.values())
    assert controls.chosen_tool() == "pan_zoom"

    fixing.viewer.layers.selection.active = fixing.viewer.layers["sample"]
    labels.visible = False
    controls.tool_buttons["paint"].click()
    # napari only paints on the selected, visible layer.
    assert labels.mode == "paint" and labels.visible
    assert fixing.viewer.layers.selection.active is labels

    labels.mode = "erase"  # e.g. napari's own button or the E key
    assert controls.chosen_tool() == "erase"
    labels.mode = "transform"  # no button for it
    assert controls.chosen_tool() is None
    controls.tool_buttons["fill"].click()
    assert labels.mode == "fill" and controls.chosen_tool() == "fill"

    labels.visible = False  # to look at the image under the labels
    controls.tool_buttons["pan_zoom"].click()
    assert labels.mode == "pan_zoom" and not labels.visible


def test_label_number_and_brush_size_go_both_ways(fixing):
    controls, labels = fixing.controls, fixing.labels
    assert controls.label_spinbox.value() == labels.selected_label == 4

    controls.label_spinbox.setValue(2)
    assert labels.selected_label == 2
    labels.selected_label = 7  # e.g. picked from a particle
    assert controls.label_spinbox.value() == 7

    controls.brush_spinbox.setValue(25)
    assert labels.brush_size == 25
    labels.brush_size = 5
    assert controls.brush_spinbox.value() == 5


def test_new_particle_takes_an_unused_number_and_paints(fixing):
    controls, labels = fixing.controls, fixing.labels
    labels.paint((15, 5), 9)  # a number past the others is in use now
    assert fixing.widget.fix.new_particle() == 10
    assert labels.selected_label == 10 and controls.label_spinbox.value() == 10
    assert labels.mode == "paint"

    controls.tool_buttons["polygon"].click()
    fixing.viewer.layers.selection.active = fixing.viewer.layers["sample"]  # looking at the image
    controls.new_particle_button.click()
    assert labels.mode == "polygon"  # a painting tool is kept
    assert fixing.viewer.layers.selection.active is labels  # and the clicks reach the labels


def test_size_filter_says_what_it_removes_and_can_be_undone(fixing):
    controls, labels, button = fixing.controls, fixing.labels, fixing.controls.remove_small_button
    # The particles have 16, 40 and 32 pixels.
    assert button.text() == "None Under 8 px" and not button.isEnabled()
    controls.min_size_spinbox.setValue(60)
    assert button.text() == "Remove 1 Under 19 px" and button.isEnabled()

    before = labels.data.copy()
    button.click()
    assert np.array_equal(labels.data, np.where(before == 1, 0, before))
    wait_until(fixing.app, lambda: controls.count_label.text() == "Particles: 2 (SAM2 found 3)")
    assert ids_shown(fixing) == ["2", "3"]
    record = {"min_percent_of_median": 60, "min_area_px": 19.2, "removed_count": 1}
    assert fixing.controller.size_filters() == [record]

    labels.paint((15, 5), 1)  # a new particle may take the number again
    assert fixing.controller.size_filters() == [record]
    controls.undo_button.click()
    controls.undo_button.click()
    assert np.array_equal(labels.data, before)
    assert fixing.controller.size_filters() == []
    controls.redo_button.click()
    assert fixing.controller.size_filters() == [record]

    controls.undo_button.click()
    controls.min_size_spinbox.setValue(70)
    button.click()  # the undone filter is not counted a second time
    assert [f["min_percent_of_median"] for f in fixing.controller.size_filters()] == [70]


@pytest.mark.parametrize("hidden", [False, True])
def test_undone_size_filter_stays_undone_after_hand_edits(fixing, hidden):
    controls, labels = fixing.controls, fixing.labels
    controls.min_size_spinbox.setValue(60)
    controls.remove_small_button.click()  # removes particle 1
    labels.visible = not hidden  # napari does not announce an undo of hidden labels
    labels.undo()
    labels.visible = True
    assert fixing.controller.size_filters() == []

    y, x = np.argwhere(labels.data == 1)[0]
    labels.fill((int(y), int(x)), 0)  # the same particle, by hand this time
    assert not (labels.data == 1).any()
    assert fixing.controller.size_filters() == []
    labels.undo()
    labels.redo()
    assert fixing.controller.size_filters() == []


def test_size_filter_stays_recorded_when_its_particle_is_painted_again(fixing):
    controls, labels = fixing.controls, fixing.labels
    before = labels.data.copy()
    controls.min_size_spinbox.setValue(60)
    controls.remove_small_button.click()  # removes particle 1
    (record,) = fixing.controller.size_filters()
    labels.data_setitem(np.nonzero(before == 1), 1)  # a hand edit, not an undo
    assert np.array_equal(labels.data, before)
    assert fixing.controller.size_filters() == [record]

    # Also once napari has forgotten the step (it keeps the last 100).
    for step in range(120):
        labels.data_setitem((np.array([15]), np.array([5])), 5 + step % 2)
    assert fixing.controller.size_filters() == [record]
    labels.undo()
    assert fixing.controller.size_filters() == [record]


def test_size_filter_waits_while_a_model_runs(flow, monkeypatch):
    button = flow.controls.remove_small_button
    flow.widget.refresh()
    assert button.text() == "Remove Small Particles" and not button.isEnabled()

    cropped = crop(flow)
    run_auto(flow, monkeypatch, cropped)
    flow.controls.min_size_spinbox.setValue(60)
    flow.widget.refresh()
    assert button.isEnabled()
    generator = GatedGenerator(cropped.data.shape[:2])
    use_generator(flow, monkeypatch, generator)
    assert flow.widget.run_sam2()
    assert not button.isEnabled() and not flow.controls.min_size_spinbox.isEnabled()
    flow.controls.min_size_spinbox.setValue(65)  # must not enable the button again
    assert not button.isEnabled()
    assert flow.widget.remove_small_particles() == 0
    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert button.isEnabled()


def test_edits_update_the_count_and_the_numbers_and_can_be_undone(fixing):
    controls, labels = fixing.controls, fixing.labels
    assert ids_shown(fixing) == ["1", "2", "3"]

    labels.fill((3, 22), 0)  # removes particle 2
    wait_until(fixing.app, lambda: controls.count_label.text() == "Particles: 2 (SAM2 found 3)")
    assert ids_shown(fixing) == ["1", "3"]

    controls.undo_button.click()
    wait_until(fixing.app, lambda: controls.count_label.text() == "Particles: 3 (SAM2 found 3)")
    assert ids_shown(fixing) == ["1", "2", "3"]
    controls.redo_button.click()
    wait_until(fixing.app, lambda: ids_shown(fixing) == ["1", "3"])

    labels.paint((15, 5), 4)
    wait_until(fixing.app, lambda: ids_shown(fixing) == ["1", "3", "4"])
    ids = fixing.viewer.layers["sample_cropped_sam2_auto_ids"]
    # The new number sits on the new particle and is no more visible than the others.
    assert np.allclose(ids.data[-1], (15, 5), atol=1)
    assert np.allclose(ids.face_color, 0) and np.allclose(ids.border_color, 0)


def test_tools_move_to_the_new_labels_after_sam2_runs_again(fixing, monkeypatch):
    old = fixing.labels
    fixing.controls.brush_spinbox.setValue(30)
    assert fixing.controller.run_segmentation() is not None
    fixing.widget.refresh()

    new = labels_of(fixing)
    assert new is not old
    assert new.brush_size == 30
    fixing.controls.tool_buttons["paint"].click()
    assert new.mode == "paint" and old.mode != "paint"
    old.mode = "erase"  # the old layer no longer moves the buttons
    assert fixing.controls.chosen_tool() == "paint"


def test_closing_the_panel_lets_go_of_the_labels(fixing):
    from qtpy.QtCore import QCoreApplication, QEvent

    labels, fix = fixing.labels, fixing.widget.fix

    def listening(emitter):
        # napari keeps (weak reference, method name) for a bound method.
        return any(isinstance(cb, tuple) and cb[0]() is fix for cb in emitter.callbacks)

    assert listening(labels.events.mode)
    fixing.widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    # Otherwise changing the layer would reach the deleted buttons.
    for emitter in (labels.events.mode, labels.events.selected_label, labels.events.brush_size):
        assert not listening(emitter)


def test_parameters_reach_sam2_and_reset(flow, monkeypatch):
    from sam_particle_counter.segmentation import AutoParams

    parameters = flow.controls.parameters
    parameters.inputs["points_per_side"].setValue(32)
    parameters.inputs["crop_n_layers"].setValue(0)
    parameters.inputs["deduplicate_masks"].setChecked(False)
    assert not parameters.inputs["iou_thresh"].isEnabled()
    assert parameters.value() == AutoParams(
        points_per_side=32, crop_n_layers=0, deduplicate_masks=False
    )

    cropped = crop(flow)
    calls = []
    generator = FakeMaskGenerator(cropped.data.shape[:2])
    monkeypatch.setattr(
        flow.controller.sam2_models, "mask_generator", lambda **p: calls.append(p) or generator
    )
    flow.widget.run_sam2()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert calls[0]["points_per_side"] == 32 and calls[0]["crop_n_layers"] == 0
    payload = labels_of(flow).metadata[METADATA_KEY]
    assert payload["sam2_params"]["deduplicate_masks"] is False
    assert payload["dedup_removed_count"] == 0

    parameters.reset_button.click()
    assert parameters.value() == AutoParams()


def test_panel_is_in_japanese_on_a_japanese_computer(napari_app, monkeypatch, tmp_path):
    from napari.components import ViewerModel

    from sam_particle_counter import i18n
    from sam_particle_counter._widget import ParticleCounterWidget

    monkeypatch.setenv(i18n.LANGUAGE_ENV, "ja")
    widget = ParticleCounterWidget(ViewerModel(), settings_path=tmp_path / "settings.yaml")
    try:
        assert widget.controls.run_button.text() == "SAM2 を実行"
        assert widget.controls.sections["image"].button.text() == "1. 画像"
    finally:
        widget.close()
        i18n.set_language("en")


# --- 5. Export ----------------------------------------------------------------


def test_export_writes_the_fixed_labels(flow, monkeypatch, tmp_path):
    run_auto(flow, monkeypatch, crop(flow))
    labels = labels_of(flow)
    labels.data = np.where(labels.data == 2, 0, labels.data)  # a manual fix
    flow.viewer.layers.selection.active = flow.image_layer  # the labels need not be selected

    result = flow.controller.export(tmp_path / "out")

    export_dir = tmp_path / "out" / "sample"
    assert result.folder == export_dir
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
    assert metadata["sam2"]["auto_params"]["points_per_side"] == 56
    assert "output_mode" not in metadata["sam2"]["auto_params"]
    assert metadata["sam2"]["model"] == "facebook/sam2.1-hiera-large"
    assert metadata["sam2"]["run_at"]

    assert int(np.load(export_dir / "sam2_labels.npy").max()) == 3
    with (export_dir / "final_blobs.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["id"] for row in rows] == ["1", "3"]
    # Global coordinates are in the source image: crop offset x=10, y=5.
    assert float(rows[0]["centroid_global_x"]) == pytest.approx(float(rows[0]["centroid_x"]) + 10)
    assert float(rows[0]["centroid_global_y"]) == pytest.approx(float(rows[0]["centroid_y"]) + 5)
    assert flow.infos[-1].startswith(f"Exported to {export_dir} (SAM2 3, final 2)")


def test_export_button_uses_the_folder_and_mark_in_the_panel(flow, monkeypatch, tmp_path):
    run_auto(flow, monkeypatch, crop(flow))
    flow.controls.output_dir_input.setText(str(tmp_path / "chosen"))
    flow.controls.reviewed_checkbox.setChecked(True)
    wait_until(flow.app, flow.controls.export_button.isEnabled)
    flow.controls.export_button.click()
    metadata = yaml.safe_load(
        (tmp_path / "chosen" / "sample" / "metadata.yaml").read_text(encoding="utf-8")
    )
    assert metadata["reviewed"] is True


def test_export_before_sam2_explains_what_to_do(flow, tmp_path):
    crop(flow)
    assert flow.controller.export(tmp_path / "out") is None
    assert flow.warnings == ["Run a model in 3. Find particles first."]
    assert not (tmp_path / "out").exists()


# --- Guide ----------------------------------------------------------------------


def guide(flow):
    """The guide's text and the buttons it marks, once the panel has caught up."""
    flow.widget.refresh()
    flow.app.processEvents()
    return flow.widget.guide.message.text(), flow.controls.recommended()


def guide_says(flow, text):
    wait_until(flow.app, lambda: text in flow.widget.guide.message.text())


def test_guide_follows_the_workflow(flow, monkeypatch, tmp_path):
    text, buttons = guide(flow)
    assert "rectangle around the area to count" in text and "sample_ROI" in text
    assert buttons == []

    # Drawing the rectangle is enough for the guide to move on.
    flow.viewer.layers["sample_ROI"].add(ROI_VERTICES, shape_type="rectangle")
    guide_says(flow, "press Crop to ROI")
    assert flow.controls.recommended() == ["crop_button"]

    cropped = flow.controller.crop_to_roi()
    text, buttons = guide(flow)
    assert "Press Run SAM2" in text and buttons == ["run_button"]

    generator = use_generator(flow, monkeypatch, GatedGenerator(cropped.data.shape[:2]))
    flow.widget.run_sam2()
    text, buttons = guide(flow)
    assert "SAM2 is finding the particles" in text and buttons == []
    generator.gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())

    text, buttons = guide(flow)
    assert "4. Fix by hand" in text and buttons == ["export_button"]

    flow.controls.output_dir_input.setText(str(tmp_path / "out"))
    assert flow.widget.export() is not None
    text, buttons = guide(flow)
    assert "Close Image" in text and buttons == ["close_image_button"]

    # Anything that changes the export asks for it again: the mark, an edit, undo.
    flow.controls.reviewed_checkbox.setChecked(True)
    assert guide(flow)[1] == ["export_button"]
    flow.widget.export()
    assert guide(flow)[1] == ["close_image_button"]
    labels = labels_of(flow)
    labels.data = np.where(labels.data == 1, 0, labels.data)
    assert guide(flow)[1] == ["export_button"]

    flow.controls.sections["settings"].set_expanded(True)
    text, buttons = guide(flow)
    assert "settings file" in text and buttons == []
    flow.controls.sections["settings"].set_expanded(False)

    flow.controller.close_image()
    text, buttons = guide(flow)
    assert "Open Image..." in text and buttons == ["open_image_button"]


def test_guide_sees_edits_after_the_panel_is_opened_again(fixing, monkeypatch, tmp_path):
    from qtpy.QtCore import QCoreApplication, QEvent

    fixing.widget.close()
    fixing.widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    again = make_flow(fixing.app, monkeypatch, tmp_path, fixing.viewer)
    try:
        again.controls.output_dir_input.setText(str(tmp_path / "out"))
        assert again.widget.export() is not None
        assert guide(again)[1] == ["close_image_button"]

        fixing.labels.paint((2, 2), int(fixing.labels.data.max()) + 1)
        assert guide(again)[1] == ["export_button"]
    finally:
        again.widget.close()


def test_guide_box_is_tall_enough_for_long_messages(flow):
    box = flow.widget.guide
    box.set_message("A long message that wraps onto many lines. " * 8)
    assert box.height() >= box.heightForWidth(box.width()) > 0


def test_guide_box_shows_with_the_panel_and_can_be_hidden(flow):
    controls, box = flow.controls, flow.widget.guide
    flow.widget.show()
    flow.app.processEvents()
    assert box.isVisible()

    box.close_button.click()
    assert not controls.show_guide_checkbox.isChecked()
    assert not box.isVisible()
    controls.save_defaults_button.click()
    saved = yaml.safe_load(flow.settings_file.read_text(encoding="utf-8"))
    assert saved["display"]["show_guide"] is False

    controls.show_guide_checkbox.setChecked(True)
    assert box.isVisible()
    flow.widget.hide()
    assert not box.isVisible()


# --- 6. Settings ------------------------------------------------------------------


SETTINGS_TEXT = """\
sam2:
  points_per_side: 24
  crop_n_layers: 0
fix:
  brush_size: 3
export:
  output_dir: results
display:
  show_guide: false
"""


@pytest.fixture
def notices(monkeypatch):
    import sam_particle_counter.widgets.settings as settings_module

    shown = SimpleNamespace(infos=[], warnings=[])
    monkeypatch.setattr(settings_module, "show_info", shown.infos.append)
    monkeypatch.setattr(settings_module, "show_warning", shown.warnings.append)
    return shown


def test_panel_starts_with_the_settings_file(napari_app, monkeypatch, tmp_path):
    from napari.components import ViewerModel

    from sam_particle_counter.segmentation import AutoParams

    (tmp_path / "settings.yaml").write_text(SETTINGS_TEXT, encoding="utf-8")
    flow = make_flow(napari_app, monkeypatch, tmp_path, ViewerModel())
    controls = flow.controls
    try:
        assert controls.parameters.value() == AutoParams(points_per_side=24, crop_n_layers=0)
        assert controls.brush_spinbox.value() == 3
        assert Path(controls.output_dir_input.text()) == (tmp_path / "results").resolve()
        assert not controls.show_guide_checkbox.isChecked()
        assert str(flow.settings_file) in controls.settings_path_label.text()

        # Reset to Defaults in the SAM2 parameters goes back to the file's values.
        controls.parameters.inputs["points_per_side"].setValue(40)
        controls.parameters.reset_button.click()
        assert controls.parameters.value().points_per_side == 24
    finally:
        flow.widget.close()


def test_save_reload_and_reset_the_settings(flow, notices, tmp_path):
    from sam_particle_counter.segmentation import AutoParams

    controls = flow.controls
    assert "is created when you save" in controls.settings_path_label.text()
    controls.parameters.inputs["points_per_side"].setValue(32)
    controls.parameters.inputs["deduplicate_masks"].setChecked(False)
    controls.brush_spinbox.setValue(7)
    controls.output_dir_input.setText(str(tmp_path / "chosen"))

    controls.save_defaults_button.click()

    saved = yaml.safe_load(flow.settings_file.read_text(encoding="utf-8"))
    assert saved["sam2"]["points_per_side"] == 32
    assert saved["sam2"]["deduplicate_masks"] is False
    assert saved["fix"]["brush_size"] == 7
    assert saved["export"]["output_dir"] == str(tmp_path / "chosen")
    assert notices.infos == [f"Saved the defaults to {flow.settings_file}."]
    assert str(flow.settings_file) in controls.settings_path_label.text()

    # Edited by hand, then read again.
    flow.settings_file.write_text(SETTINGS_TEXT, encoding="utf-8")
    controls.reload_settings_button.click()
    assert controls.parameters.value() == AutoParams(points_per_side=24, crop_n_layers=0)
    assert controls.brush_spinbox.value() == 3

    controls.reset_settings_button.click()
    assert controls.parameters.value() == AutoParams()
    assert controls.brush_spinbox.value() == 10
    assert Path(controls.output_dir_input.text()) == (tmp_path / "outputs").resolve()
    assert controls.show_guide_checkbox.isChecked()
    backup = flow.settings_file.with_name("settings.yaml.bak")
    assert backup.read_text(encoding="utf-8") == SETTINGS_TEXT
    assert notices.infos[-1] == (
        "Restored the recommended values. The previous file is kept as settings.yaml.bak."
    )
    assert notices.warnings == []


def test_unchanged_relative_output_folder_stays_relative(flow):
    flow.settings_file.write_text("export:\n  output_dir: results\n", encoding="utf-8")
    flow.controls.reload_settings_button.click()
    flow.controls.save_defaults_button.click()
    saved = yaml.safe_load(flow.settings_file.read_text(encoding="utf-8"))
    assert saved["export"]["output_dir"] == "results"


def test_brush_size_from_the_settings_reaches_the_labels(fixing):
    fixing.settings_file.write_text("fix:\n  brush_size: 25\n", encoding="utf-8")
    fixing.controls.reload_settings_button.click()
    assert fixing.labels.brush_size == 25


def test_problems_in_the_settings_file_are_shown(flow, notices):
    flow.settings_file.write_text("fix:\n  brush_size: 0\ncolour: red\n", encoding="utf-8")
    flow.controls.reload_settings_button.click()
    assert notices.warnings == [
        "Settings file: 'fix.brush_size': expected a whole number from 1 to 200, got 0; "
        "using the recommended value",
        "Settings file: unknown section 'colour' ignored",
    ]
    assert flow.controls.brush_spinbox.value() == 10


def test_language_is_saved_and_used_when_the_panel_opens_again(
    napari_app, monkeypatch, tmp_path, notices
):
    from napari.components import ViewerModel

    from sam_particle_counter import i18n
    from sam_particle_counter._widget import ParticleCounterWidget

    monkeypatch.delenv(i18n.LANGUAGE_ENV)
    monkeypatch.setattr(i18n, "system_language", lambda: "en")
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text("sam2:\n  points_per_side: 24\n", encoding="utf-8")
    widget = ParticleCounterWidget(ViewerModel(), settings_path=settings_file)
    try:
        combo = widget.controls.language_combo
        assert combo.currentData() == "auto"
        combo.setCurrentIndex(combo.findData("ja"))
        # Only the language is written; the panel stays as it is until opened again.
        saved = yaml.safe_load(settings_file.read_text(encoding="utf-8"))
        assert saved["display"]["language"] == "ja"
        assert saved["sam2"]["points_per_side"] == 24
        assert notices.infos == ["言語を保存しました。パネルを開き直すと切り替わります。"]
        assert widget.controls.run_button.text() == "Run SAM2"
    finally:
        widget.close()

    widget = ParticleCounterWidget(ViewerModel(), settings_path=settings_file)
    try:
        assert widget.controls.run_button.text() == "SAM2 を実行"
        assert widget.controls.language_combo.currentData() == "ja"
    finally:
        widget.close()
        i18n.set_language("en")


# --- Images opened from files, exported and reopened ------------------------------


@pytest.fixture
def from_file(napari_app, monkeypatch, tmp_path):
    """The workflow on an image opened from a file, exported once with a manual fix."""
    from napari.components import ViewerModel
    from napari.plugins import _initialize_plugins

    _initialize_plugins()  # napari.Viewer does this; the built-in image reader needs it
    flow = make_flow(napari_app, monkeypatch, tmp_path, ViewerModel())
    flow.source = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    flow.image = tmp_path / "images" / "sample.png"
    flow.image.parent.mkdir()
    cv2.imwrite(str(flow.image), cv2.cvtColor(flow.source, cv2.COLOR_RGB2BGR))
    assert flow.controller.open_image(flow.image)
    napari_app.processEvents()
    flow.image_layer = flow.viewer.layers["sample"]
    flow.out = tmp_path / "out"
    run_auto(flow, monkeypatch, crop(flow))
    labels = labels_of(flow)
    labels.data = np.where(labels.data == 2, 0, labels.data)  # a manual fix
    flow.controller.export(flow.out)
    flow.export_dir = flow.out / "sample"
    flow.widget.refresh()  # as the panel does right after these steps
    try:
        yield flow
    finally:
        try:
            flow.widget.close()
        except RuntimeError:  # the test deleted the panel
            pass
        napari_app.processEvents()


def test_export_records_the_source_file(from_file):
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["input"]["path"] == str(from_file.image.resolve())
    assert len(metadata["input"]["sha256"]) == 64


def test_switch_models_and_reopen_the_recorded_run(from_file, monkeypatch):
    from sam_particle_counter.sam3_model import REVISION, Sam3Params

    flow = from_file
    c = flow.controls
    assert c.model_combo.currentData() == "sam2" and c.sam3_parameters.isHidden()
    c.set_model("sam3")
    assert c.parameters_section.isHidden() and not c.sam3_parameters.isHidden()
    assert c.run_button.text() == "Run SAM 3"
    c.sam3_parameters.set_value(Sam3Params("seeds", 0.75, 0.4))
    c.reviewed_checkbox.setChecked(True)
    c.output_dir_input.setText(str(flow.out))
    calls = []

    def predict(image, params):
        calls.append(params)
        np.testing.assert_array_equal(image, flow.source[5:25, 10:40])
        return box_mask((20, 30), 1, 1, 6, 8)[None], np.array([0.9])

    monkeypatch.setattr(flow.controller.sam3_models, "load", lambda: None)
    monkeypatch.setattr(flow.controller.sam3_models, "predict", predict)
    c.run_button.click()
    assert not c.model_combo.isEnabled()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert calls == [Sam3Params("seeds", 0.75, 0.4)]
    assert flow.questions[-1] == "Run SAM 3 again"
    assert not c.reviewed_checkbox.isChecked()
    assert "sample_cropped_sam2_auto_labels" not in flow.viewer.layers
    assert "sample_cropped_sam3_auto_ids" in flow.viewer.layers
    labels = flow.controller.labels_layer()
    assert labels.name == "sample_cropped_sam3_auto_labels"
    assert labels.editable and not flow.controller.original_labels_layer().editable
    labels.paint((15, 20), 2)
    c.set_model("sam2")
    c.sam3_parameters.prompt.setText("other prompt")
    flow.widget.refresh()
    assert c.count_label.text() == "Particles: 2 (SAM 3 found 1)"
    result = flow.widget.export()
    assert result.folder == flow.out / "sample_sam3"
    assert result.metadata["sam3"]["revision"] == REVISION
    assert result.metadata["sam3"]["auto_params"]["prompt"] == "seeds"
    assert "sam2" not in result.metadata
    assert (result.folder / "sam3_labels.npy").is_file()
    assert (flow.out / "sample" / "sam2_labels.npy").is_file()
    assert flow.widget.reopen(result.folder)
    assert c.model_combo.currentData() == "sam3"
    assert c.sam3_parameters.value() == calls[0]
    assert flow.controller.particle_counts() == (2, 1)
    second = flow.widget.export()
    assert second.folder == result.folder
    assert second.metadata["sam3"] == result.metadata["sam3"]
    with second.summary_csv.open(encoding="utf-8-sig") as stream:
        original, new = csv.DictReader(stream)
    assert original["backend"] == "sam2" and original["sam2_count"] == "3"
    assert new["backend"] == "sam3" and new["sam2_count"] == ""
    assert new["sam3_count"] == "1" and new["sam3_prompt"] == "seeds"
    assert new["sam3_threshold"] == "0.75" and new["sam3_mask_threshold"] == "0.4"
    # Re-run with the initial backend on the same crop.
    c.set_model("sam2")
    c.run_button.click()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert "sample_cropped_sam3_auto_labels" not in flow.viewer.layers
    assert int(labels_of(flow).data.max()) == 3


@pytest.mark.parametrize("cached", [False, True])
def test_the_first_sam3_run_says_it_downloads(from_file, monkeypatch, cached):
    from sam_particle_counter import sam3_model

    flow = from_file
    c = flow.controls
    c.set_model("sam3")
    checkpoint = Path("model.safetensors") if cached else None
    monkeypatch.setattr(sam3_model, "cached_checkpoint", lambda: checkpoint)
    model = flow.controller.sam3_models
    gate = threading.Event()
    monkeypatch.setattr(model, "load", lambda: gate.wait(10))
    monkeypatch.setattr(model, "predict", lambda *_: (np.empty((0, 1, 1)), np.empty(0)))
    c.run_button.click()
    flow.widget._show_job()
    text = c.progress_label.text()
    gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    if cached:
        assert text == "Loading SAM 3..."
    else:
        assert text.startswith("Downloading and loading SAM 3 (first run only, about 3.4 GB)... ")


def test_sam3_empty_prompt_no_detections_and_cancel_keep_edits(from_file, monkeypatch):
    import sam_particle_counter._widget as widget_module

    flow = from_file
    old = labels_of(flow)
    c = flow.controls
    c.set_model("sam3")
    monkeypatch.setattr(widget_module, "show_warning", flow.warnings.append)
    c.sam3_parameters.prompt.clear()
    assert not flow.widget.run_segmentation()
    assert "brown objects" in flow.warnings[-1] and not flow.questions
    c.sam3_parameters.prompt.setText("seeds")
    model = flow.controller.sam3_models
    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(model, "predict", lambda *_: (np.empty((0, 1, 1)), np.empty(0)))
    c.run_button.click()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert "SAM 3 found no particles" in flow.warnings[-1]
    assert labels_of(flow) is old and old.editable
    gate = threading.Event()
    monkeypatch.setattr(model, "load", lambda: gate.wait(10))
    c.run_button.click()
    c.cancel_button.click()
    gate.set()
    wait_until(flow.app, lambda: not flow.widget.is_running())
    assert labels_of(flow) is old and old.editable
    assert c.progress_label.text() == "Canceled."


@pytest.mark.parametrize("other_device, kept", [("cuda", True), ("cpu", False), ("mps", False)])
def test_the_other_model_stays_loaded_only_on_an_nvidia_gpu(flow, monkeypatch, other_device, kept):
    import sam_particle_counter.controller as controller_module
    from sam_particle_counter.sam3_model import Sam3Params

    controller = flow.controller
    controller.sam2_models.device = other_device
    monkeypatch.setattr(controller_module.segmentation, "segment", lambda models, *a, **k: models)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    assert controller.predict(image, Sam3Params()) is controller.sam3_models
    assert (controller.sam2_models.device == other_device) is kept


def test_out_of_gpu_memory_releases_the_other_model_and_tries_again(flow, monkeypatch):
    import torch

    import sam_particle_counter.controller as controller_module
    from sam_particle_counter.sam3_model import Sam3Params

    controller = flow.controller
    controller.sam2_models.device = "cuda"
    seen = []

    def segment(models, *args, **kwargs):
        seen.append(controller.sam2_models.device)
        if len(seen) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "result"

    monkeypatch.setattr(controller_module.segmentation, "segment", segment)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    assert controller.predict(image, Sam3Params()) == "result"
    assert seen == ["cuda", None]

    # With nothing left to free, the error reaches the panel as before.
    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(controller_module.segmentation, "segment", out_of_memory)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        controller.predict(image, Sam3Params())


def test_save_sam3_settings_and_reset_to_sam2(flow):
    from sam_particle_counter.sam3_model import Sam3Params

    c = flow.controls
    c.set_model("sam3")
    c.sam3_parameters.set_value(Sam3Params("seeds: red", 0.66, 0.4))
    c.save_defaults_button.click()
    c.set_model("sam2")
    c.sam3_parameters.prompt.clear()
    c.reload_settings_button.click()
    assert c.model_combo.currentData() == "sam3"
    assert c.sam3_parameters.value() == Sam3Params("seeds: red", 0.66, 0.4)
    c.reset_settings_button.click()
    assert c.model_combo.currentData() == "sam2"
    assert c.sam3_parameters.value() == Sam3Params()


def test_opening_an_image_asks_to_replace_the_open_one(from_file, tmp_path):
    other = tmp_path / "images" / "other.png"
    cv2.imwrite(str(other), np.zeros((12, 16, 3), dtype=np.uint8))

    from_file.answer = False
    assert not from_file.controller.open_image(other)
    assert "sample_cropped" in from_file.viewer.layers

    from_file.answer = True
    assert from_file.controller.open_image(other)
    assert from_file.questions == ["Replace the open image", "Replace the open image"]
    assert [layer.name for layer in from_file.viewer.layers] == ["other", "other_ROI"]
    assert from_file.controller.names.image == "other"


def test_reopened_analysis_can_be_edited_and_exported_again(from_file):
    from_file.controls.output_dir_input.setText("somewhere else")
    assert from_file.widget.reopen(from_file.export_dir)
    from_file.app.processEvents()

    layers = from_file.viewer.layers
    assert from_file.questions == ["Replace the open image"]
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
    assert from_file.controls.output_dir_input.text() == str(from_file.out)
    assert from_file.warnings == []

    # Another fix, then export again from the panel: the same folder is overwritten.
    final.data = np.where(final.data == 3, 0, final.data)
    from_file.controls.export_button.click()
    assert sorted(p.name for p in from_file.out.iterdir()) == ["particle_counts.csv", "sample"]
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["counts"]["final_count"] == 1
    assert metadata["counts"]["sam2_after_dedup_count"] == 3
    assert metadata["counts"]["dedup_removed_count"] == 1
    assert metadata["sam2"]["auto_params"]["points_per_side"] == 56
    with (from_file.out / "particle_counts.csv").open(encoding="utf-8-sig") as f:
        (row,) = list(csv.DictReader(f))
    assert row["final_count"] == "1"


def test_size_filter_is_recorded_apart_from_hand_edits(from_file):
    def exported():
        text = (from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8")
        with (from_file.out / "particle_counts.csv").open(encoding="utf-8-sig") as f:
            (row,) = list(csv.DictReader(f))
        return yaml.safe_load(text), row

    # Particle 2 was removed by hand; 1 and 3 have 16 and 32 pixels.
    metadata, row = exported()
    assert metadata["size_filters"] == [] and row["size_filter_removed_count"] == "0"
    from_file.controls.min_size_spinbox.setValue(70)
    from_file.controls.remove_small_button.click()
    from_file.controller.export(from_file.out)
    metadata, row = exported()
    record = {"min_percent_of_median": 70, "min_area_px": 16.8, "removed_count": 1}
    assert metadata["size_filters"] == [record]
    counts = metadata["counts"]
    assert (counts["size_filter_removed_count"], counts["final_count"]) == (1, 1)
    assert counts["manual_delta_count_net"] == -1  # the one removed by hand
    assert row["size_filter_removed_count"] == "1"

    # The record survives reopening and exporting again.
    assert from_file.widget.reopen(from_file.export_dir)
    from_file.controller.export(from_file.out)
    assert exported()[0]["size_filters"] == [record]


def test_reviewed_mark_is_kept_and_feeds_the_ml_dataset(from_file):
    controls = from_file.controls
    controls.output_dir_input.setText(str(from_file.out))
    assert controls.reviewed_checkbox.isChecked() is False
    controls.dataset_button.click()
    assert "No usable reviewed exports" in from_file.warnings[-1]

    controls.reviewed_checkbox.setChecked(True)
    controls.export_button.click()
    metadata = yaml.safe_load((from_file.export_dir / "metadata.yaml").read_text(encoding="utf-8"))
    assert metadata["reviewed"] is True
    with (from_file.out / "particle_counts.csv").open(encoding="utf-8-sig") as f:
        (row,) = list(csv.DictReader(f))
    assert row["reviewed"] == "True"

    # Closing the image clears the mark; reopening brings it back.
    assert from_file.controller.close_image()
    from_file.widget.refresh()
    assert controls.reviewed_checkbox.isChecked() is False
    assert from_file.widget.reopen(from_file.export_dir)
    from_file.widget.refresh()
    assert controls.reviewed_checkbox.isChecked() is True

    controls.dataset_button.click()
    coco = json.loads((from_file.out / "ml_dataset" / "annotations.json").read_text(encoding="utf-8"))
    assert [image["file_name"] for image in coco["images"]] == ["sample.png"]
    assert [a["label_id"] for a in coco["annotations"]] == [1, 3]  # label 2 was erased by hand
    assert from_file.infos[-1].startswith("ML dataset: 1 images, 2 particles")


def test_reopening_asks_for_a_moved_image_and_checks_it(from_file, monkeypatch, tmp_path):
    moved = tmp_path / "moved.png"
    from_file.image.rename(moved)
    asked = []

    def pick(analysis):
        asked.append(analysis.image_name)
        return pick.answer

    monkeypatch.setattr(from_file.controller, "ask_source_image", pick)

    pick.answer = None  # canceled
    assert from_file.controller.reopen(from_file.export_dir) is None
    pick.answer = tmp_path / "images" / "unrelated.png"
    cv2.imwrite(str(pick.answer), np.zeros((40, 50, 3), dtype=np.uint8))
    assert from_file.controller.reopen(from_file.export_dir) is None
    assert "SHA-256" in from_file.warnings[-1]
    assert "sample_cropped" in from_file.viewer.layers  # nothing was replaced

    pick.answer = moved
    assert from_file.controller.reopen(from_file.export_dir) is not None
    assert asked == ["sample", "sample", "sample"]
    assert np.array_equal(from_file.viewer.layers["sample"].data, from_file.source)


def test_reopening_an_old_export_explains_why_it_cannot(from_file, tmp_path):
    old = tmp_path / "sample_20260421T094932Z"
    old.mkdir()
    (old / "run_metadata.json").write_text("{}", encoding="utf-8")
    assert from_file.controller.reopen(old) is None
    assert "older version" in from_file.warnings[-1]


def test_plugin_manifest_points_to_the_widget():
    from npe2 import PluginManifest

    manifest = PluginManifest.from_distribution("sam-particle-counter")
    (command,) = manifest.contributions.commands
    assert command.python_name == "sam_particle_counter._widget:ParticleCounterWidget"
    assert manifest.contributions.widgets[0].command == command.id
