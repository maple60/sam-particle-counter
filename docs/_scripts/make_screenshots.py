"""Retake the screenshots of the manual (docs/images/<language>/*.webp).

    uv run python docs/_scripts/make_screenshots.py en
    uv run python docs/_scripts/make_screenshots.py ja

It opens napari with the panel, goes through the workflow on
examples/data/example_01.jpg with a real SAM2 run (about a minute on a GPU),
then a SAM 3 run if its weights are already downloaded (see "First use of
SAM 3" in the manual), and grabs the window at each step, with red boxes around the controls the
manual talks about. The settings file and the export go to a temporary
folder, and the paths shown in the panel are replaced by a placeholder, so no
folder of this computer appears in the pictures.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
LANGUAGE = sys.argv[1] if len(sys.argv) > 1 else "en"
if LANGUAGE not in ("en", "ja"):
    sys.exit("usage: make_screenshots.py en|ja")
os.environ["SAM_PARTICLE_COUNTER_LANGUAGE"] = LANGUAGE
OUT = REPO / "docs" / "images" / LANGUAGE
SCRATCH = Path(tempfile.mkdtemp(prefix="sam-particle-counter-shots-"))
# Shown in the pictures instead of this computer's folders.
SHOWN_FOLDER = "C:\\Users\\you\\sam-particle-counter"

# A settings file made from the example, as the launchers do on the first start.
settings_file = SCRATCH / "sam_particle_counter.yaml"
settings_file.write_text(
    (REPO / "sam_particle_counter.example.yaml").read_text(encoding="utf-8"), encoding="utf-8"
)

import napari  # noqa: E402
from napari._qt.dialogs.qt_notification import NapariQtNotification  # noqa: E402
from qtpy.QtCore import QPoint, QRect  # noqa: E402
from qtpy.QtGui import QColor, QPainter, QPen  # noqa: E402
from qtpy.QtWidgets import QMessageBox  # noqa: E402

from sam_particle_counter import sam3_model  # noqa: E402
from sam_particle_counter._widget import ParticleCounterWidget  # noqa: E402
from sam_particle_counter.i18n import tr  # noqa: E402

viewer = napari.Viewer(title="napari")
widget = ParticleCounterWidget(viewer, settings_path=settings_file)
viewer.window.add_dock_widget(widget, name="SAM Particle Counter", area="right")
window = viewer.window._qt_window
window.resize(1600, 1000)
window.show()
app = napari.qt.get_qapp()
controller, controls = widget.controller, widget.controls
controller.confirm = lambda title, text: True
controls.settings_path_label.setText(
    tr("settings.file", path=SHOWN_FOLDER + "\\sam_particle_counter.yaml")
)
controls.output_dir_input.setText(SHOWN_FOLDER + "\\outputs")


def pump(seconds=0.0, until=None, timeout=600):
    """Let Qt run for ``seconds``, or until ``until()`` is true."""
    end, deadline = time.monotonic() + seconds, time.monotonic() + timeout
    while time.monotonic() < end or (until is not None and not until()):
        app.processEvents()
        time.sleep(0.02)
        if time.monotonic() > deadline:
            raise TimeoutError("the panel did not get there in time")


def save(pixmap, name):
    path = SCRATCH / f"{name}.png"
    pixmap.save(str(path))
    cv2.imwrite(str(OUT / f"{name}.webp"), cv2.imread(str(path)), [cv2.IMWRITE_WEBP_QUALITY, 85])
    print("wrote", OUT / f"{name}.webp", flush=True)


def shot(name, *groups):
    """Grab the window with a red box around each group of widgets."""
    widget.refresh()
    pump(0.5)
    for notification in window.findChildren(NapariQtNotification):
        notification.close()
    pump(0.2)
    pixmap = window.grab()
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#D93025"), 4))
    frame = pixmap.rect().adjusted(3, 3, -3, -3)
    for group in groups:
        rect = QRect()
        for w in group:
            rect = rect.united(QRect(w.mapTo(window, QPoint(0, 0)), w.size()))
        painter.drawRoundedRect(rect.adjusted(-5, -5, 5, 5).intersected(frame), 6, 6)
    painter.end()
    save(pixmap, name)


pump(0.5)
shot("open_image", [controls.open_image_button], [widget.guide])

assert controller.open_image(REPO / "examples" / "data" / "example_01.jpg")
pump(0.5)
roi = viewer.layers["example_01_ROI"]
roi.add(
    np.array([[826, 845], [826, 2205], [2047, 2205], [2047, 845]], float),
    shape_type="rectangle",
)
roi.selected_data = {0}
shot("crop_roi_01", [controls.crop_button])

controller.crop_to_roi()
shot("crop_roi_02", [controls.run_button])

progress = []
widget._relay.progress.connect(lambda done, total: progress.append((done, total)))
widget.run_sam2()
pump(until=lambda: progress and progress[-1][1] and progress[-1][0] >= 0.4 * progress[-1][1])
shot("sam2_running", [controls.cancel_button, controls.progress_bar, controls.progress_label])
pump(until=lambda: not widget.is_running())
print("SAM2:", controls.progress_label.text(), flush=True)
shot("sam2_segmentation", [controls.count_label])

shot("size_filter", [controls.min_size_spinbox, controls.remove_small_button])

controls.new_particle_button.click()
shot(
    "fix_tools",
    [
        *controls.tool_buttons.values(),
        controls.label_spinbox,
        controls.new_particle_button,
        controls.brush_spinbox,
        controls.undo_button,
        controls.redo_button,
    ],
)
controls.tool_buttons["pan_zoom"].click()

shot(
    "export",
    [controls.output_dir_input, controls.browse_button, controls.reviewed_checkbox, controls.export_button],
)

controls.open_sections("settings")
shot(
    "settings",
    [
        controls.settings_path_label,
        controls.save_defaults_button,
        controls.open_settings_button,
        controls.reload_settings_button,
        controls.reset_settings_button,
        controls.language_combo,
    ],
    [controls.show_guide_checkbox],
)
controls.open_sections("fix", "export")

# The same crop with SAM 3; its result replaces the SAM2 labels.
if sam3_model.cached_checkpoint() is None:
    print("SAM 3 is not downloaded: sam3_segmentation.webp was not retaken", flush=True)
else:
    controls.set_model("sam3")
    widget.run_segmentation()
    pump(until=lambda: not widget.is_running())
    print("SAM 3:", controls.progress_label.text(), flush=True)
    controls.open_sections("segment", "fix")
    shot(
        "sam3_segmentation",
        [controls.model_combo, controls.sam3_parameters, controls.run_button],
        [controls.count_label],
    )
    controls.open_sections("fix", "export")

box = QMessageBox(
    QMessageBox.Icon.Question,
    tr("confirm.close.title"),
    tr("confirm.close", count=len(viewer.layers)),
    QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
    window,
)
box.show()
pump(0.5)
save(box.grab(), "close_image")
box.close()
# Leave without the dialogs napari shows on closing.
os._exit(0)
