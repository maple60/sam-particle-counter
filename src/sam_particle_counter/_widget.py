"""The dock widget napari opens (Plugins > SAM Particle Counter).

It builds the panel (:mod:`.widgets.controls`), connects its buttons to the
controller (:mod:`.controller`) and runs inference in a background thread, so
the window stays responsive and shows progress. To find what a
button does, start at :meth:`ParticleCounterWidget._connect`.

Inference runs in a new Python thread for each run. Running it from Qt's thread
pool (superqt's ``create_worker``) crashed the second run on Windows with a
heap corruption (0xc0000374), even without touching any layer.

The defaults (model and parameters, brush size, output folder, guide, language)
come from the settings file (:mod:`.settings`, section 6 of the panel), and
a box over the image says what to do next (:mod:`.widgets.guide`,
:mod:`.widgets.navigation`).

The standalone launcher (``sam-particle-counter``) uses the same widget.
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import QObject, QTimer, Signal
from qtpy.QtWidgets import QFileDialog, QWidget

from . import sam3_model, segmentation
from .controller import Stage, WorkflowController, image_filter
from .i18n import MODEL_NAMES, choose_language, set_language, tr
from .sam2_model import Sam2Models
from .sam3_model import Sam3Params
from .widgets.controls import STAGE_SECTIONS, PanelControls
from .widgets.fix import FixTools
from .widgets.guide import GuideBox
from .widgets.navigation import WorkflowNavigation
from .widgets.settings import PanelSettings, settings_language

# How often the elapsed time is redrawn during inference (ms).
TICK_MS = 500
# The remaining time is guessed once this share of the work is done.
MIN_FRACTION_FOR_ESTIMATE = 0.05


class _Relay(QObject):
    """Carries calls from the worker thread to the main thread (Qt queues them)."""

    message = Signal(str)
    progress = Signal(int, int)
    # The job, and the SegmentationResult or the exception.
    done = Signal(object, object, object)


def _emit(relay: _Relay, signal: str, *args: Any) -> None:
    """Emit from the worker thread; the panel may have been closed meanwhile."""
    try:
        getattr(relay, signal).emit(*args)
    except RuntimeError:  # the relay was deleted with the panel
        pass


@dataclass
class _SegmentationJob:
    image_name: str
    backend: str
    started: float = field(default_factory=time.monotonic)
    cancel: threading.Event = field(default_factory=threading.Event)
    done: int = 0
    total: int = 0
    # When the amount of work became known (the model had loaded).
    steps_started: float | None = None
    thread: threading.Thread | None = None
    # SAM 3 is not in the cache yet: loading starts with a 3.4 GB download.
    downloading: bool = False


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


class ParticleCounterWidget(QWidget):
    def __init__(
        self,
        napari_viewer: Any,
        parent: QWidget | None = None,
        settings_path: str | Path | None = None,
    ):
        super().__init__(parent)
        # The language is read from the settings file before any text is created.
        settings_path = PanelSettings.resolve_path(settings_path)
        set_language(choose_language(settings_language(settings_path)))
        self.viewer = napari_viewer
        self._relay = _Relay(self)
        self._relay.message.connect(show_info)
        self._relay.progress.connect(self._on_progress)
        self._relay.done.connect(self._on_segmentation_done)
        self._job: _SegmentationJob | None = None
        self._shown_stage: Stage | None = None
        self._shown_image: str | None = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(100)
        self._refresh_timer.timeout.connect(self.refresh)
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(TICK_MS)
        self._tick_timer.timeout.connect(self._show_job)

        self.controls = PanelControls()
        self.setLayout(self.controls.create_layout())
        self.settings = PanelSettings(self.controls, settings_path)
        self.settings.load_and_apply()
        self.controller = WorkflowController(
            napari_viewer,
            Sam2Models(notify=self._relay.message.emit),
            dialog_parent=self,
            on_change=self.schedule_refresh,
        )
        self.fix = FixTools(self.controller, self.controls)
        # Shown over the window when the panel is (see showEvent).
        self.guide = GuideBox(self)
        self.navigation = WorkflowNavigation(self)
        self._connect()
        self.refresh()

    def _connect(self) -> None:
        c = self.controls
        c.open_image_button.clicked.connect(self.choose_image)
        c.reopen_button.clicked.connect(self.choose_analysis)
        c.close_image_button.clicked.connect(self.controller.close_image)
        c.crop_button.clicked.connect(self.controller.crop_to_roi)
        c.run_button.clicked.connect(self.run_segmentation)
        c.cancel_button.clicked.connect(self.cancel_segmentation)
        c.min_size_spinbox.valueChanged.connect(lambda *_: self._show_small_particles())
        c.remove_small_button.clicked.connect(self.remove_small_particles)
        c.browse_button.clicked.connect(self.choose_output_dir)
        c.export_button.clicked.connect(self.export)
        c.dataset_button.clicked.connect(self.build_dataset)
        c.save_defaults_button.clicked.connect(self.settings.save_current)
        c.open_settings_button.clicked.connect(self.settings.open_file)
        c.reload_settings_button.clicked.connect(self.settings.reload)
        c.reset_settings_button.clicked.connect(self.settings.reset_to_defaults)
        c.language_combo.currentIndexChanged.connect(
            lambda *_: self.settings.save_language(c.language_combo.currentData())
        )
        c.show_guide_checkbox.toggled.connect(self._show_guide)
        self.guide.dismissed.connect(lambda: c.show_guide_checkbox.setChecked(False))
        controller, fix, guide, job = self.controller, self.fix, self.guide, lambda: self._job
        # Python callables, so they still run after Qt has deleted the widget.
        self.destroyed.connect(lambda *_: _shut_down(controller, fix, guide, job()))

    # --- Panel state ------------------------------------------------------------

    def schedule_refresh(self) -> None:
        """Refresh soon; many layer events arrive together."""
        try:
            self._follow_image()
            self._refresh_timer.start()
        except RuntimeError:  # the widget has been deleted
            pass

    def _follow_image(self) -> None:
        """Clear the reviewed mark as soon as another image is opened (it is not reviewed yet)."""
        controller = getattr(self, "controller", None)
        if controller is None:  # still being built; __init__ refreshes at the end
            return
        names = controller.names
        image_name = names.image if names else None
        if image_name != self._shown_image:
            self._shown_image = image_name
            self.controls.reviewed_checkbox.setChecked(False)

    def refresh(self) -> None:
        c, controller = self.controls, self.controller
        stage, busy = controller.stage(), self._job is not None
        c.set_stage(stage, busy=busy)
        self._follow_image()
        image = controller.image_layer()
        names = controller.names
        c.set_image(image.name if image else None, image.data.shape if image else None)
        c.roi_hint.setText(tr("roi.hint", layer=names.roi if names else "<image>_ROI"))
        if busy and controller.labels_layer() is not None:
            c.fix_hint.setText(tr("fix.locked", model=MODEL_NAMES[self._job.backend]))
        else:
            c.fix_hint.setText(tr("fix.hint", layer=names.labels if names else "labels"))
        self.fix.attach()
        controller.refresh_ids()
        c.set_counts(controller.particle_counts(), names.backend if names else "sam2")
        self._show_small_particles()
        if stage != self._shown_stage:
            self._shown_stage = stage
            c.open_sections(*STAGE_SECTIONS[stage])
        self.navigation.refresh()

    # --- Guide ------------------------------------------------------------------

    def _show_guide(self, visible: bool) -> None:
        if visible and self.isVisible():
            # Over the window the panel is in; a floating panel is a window of its own.
            self.guide.show_on(self.window(), avoid=self)
        else:
            self.guide.hide()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._show_guide(self.controls.show_guide_checkbox.isChecked())

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.guide.hide()

    # --- 1. Image -----------------------------------------------------------------

    def _start_dir(self) -> str:
        output_dir = Path(self.controls.output_dir_input.text())
        return str(output_dir if output_dir.is_dir() else Path.cwd())

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("dialog.open_image"), str(Path.cwd()), image_filter()
        )
        if path:
            self.controller.open_image(path)

    def choose_analysis(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("dialog.reopen"), self._start_dir())
        if folder:
            self.reopen(folder)

    def reopen(self, folder: str | Path) -> bool:
        analysis = self.controller.reopen(folder)
        if analysis is None:
            return False
        # Exporting again then updates the same folder.
        self.controls.output_dir_input.setText(str(analysis.folder.parent))
        self.controls.reviewed_checkbox.setChecked(analysis.reviewed)
        self.controls.set_model(analysis.backend)
        if analysis.backend == "sam3":
            self.controls.sam3_parameters.set_value(Sam3Params(**analysis.run["sam3_params"]))
        self.controls.show_progress(None)
        return True

    # --- 3. Find particles --------------------------------------------------------

    def run_sam2(self) -> bool:
        """Explicit SAM2 run for existing scripts."""
        if self._job is None:
            self.controls.set_model("sam2")
        return self.run_segmentation()

    def run_segmentation(self) -> bool:
        """Read the selected model and its parameters before leaving the Qt thread."""
        if self._job is not None:
            show_info(tr("msg.busy", model=MODEL_NAMES[self._job.backend]))
            return False
        backend = self.controls.model_combo.currentData()
        if backend == "sam3":
            params = self.controls.sam3_parameters.value()
            if not params.prompt:
                show_warning(tr("sam3.empty"))
                self.controls.sam3_parameters.prompt.setFocus()
                return False
        else:
            params = self.controls.parameters.value()
        image_rgb = self.controller.prepare_segmentation(backend)
        if image_rgb is None:
            return False
        job = _SegmentationJob(
            image_name=self.controller.names.image,
            backend=backend,
            downloading=backend == "sam3" and sam3_model.cached_checkpoint() is None,
        )
        predict, relay = self.controller.predict, self._relay
        image_rgb = image_rgb.copy()  # the thread's own pixels, not a view of the layer

        def work() -> None:
            result = error = None
            try:
                result = predict(
                    image_rgb,
                    params,
                    progress=lambda done, total: _emit(relay, "progress", done, total),
                    is_cancelled=job.cancel.is_set,
                )
            except BaseException as caught:  # noqa: BLE001 - reported in the main thread
                error = caught
            _emit(relay, "done", job, result, error)

        job.thread = threading.Thread(target=work, name=backend, daemon=True)
        self._job = job
        # Edits made now would be lost when the result replaces the labels.
        self.controller.lock_labels(True)
        self._show_job()
        self._tick_timer.start()
        self.refresh()
        job.thread.start()
        return True

    def cancel_segmentation(self) -> None:
        if self._job is not None:
            self._job.cancel.set()
            self._show_job()

    def is_running(self) -> bool:
        return self._job is not None

    def _on_progress(self, done: int, total: int) -> None:
        job = self._job
        if job is None:
            return
        if total and not job.total:
            job.steps_started = time.monotonic()
        job.done, job.total = done, total
        self._show_job()

    def _show_job(self) -> None:
        job = self._job
        if job is None:
            return
        now = time.monotonic()
        elapsed = format_seconds(now - job.started)
        if job.cancel.is_set():
            text = tr("progress.cancelling")
        elif not job.total and job.downloading:
            text = tr("sam3.downloading", elapsed=elapsed)
        elif not job.total:
            text = tr("progress.loading", model=MODEL_NAMES[job.backend])
        elif job.done >= job.total:
            key = "sam3.finishing" if job.backend == "sam3" else "progress.finishing"
            text = tr(key, elapsed=elapsed)
        else:
            fraction = job.done / job.total
            text = tr("progress.running", elapsed=elapsed)
            if fraction >= MIN_FRACTION_FOR_ESTIMATE and job.steps_started is not None:
                spent = now - job.steps_started
                remaining = spent * (1 - fraction) / fraction
                text = tr(
                    "progress.remaining", elapsed=elapsed, remaining=format_seconds(remaining)
                )
        self.controls.show_progress(job.done, job.total, text)
        self.controls.cancel_button.setEnabled(not job.cancel.is_set())

    def _on_segmentation_done(
        self,
        job: _SegmentationJob,
        result: segmentation.SegmentationResult | None,
        error: BaseException | None,
    ) -> None:
        if job is not self._job:
            return
        self._job = None
        self._tick_timer.stop()
        if isinstance(error, segmentation.Cancelled) or (error is None and job.cancel.is_set()):
            self.controls.show_progress(None, text=tr("progress.cancelled"))
        elif error is not None:
            traceback.print_exception(type(error), error, error.__traceback__)
            model = MODEL_NAMES[job.backend]
            self.controls.show_progress(None, text=tr("progress.failed", model=model))
            show_warning(tr("msg.segment_failed", model=model, error=error))
        else:
            labels = self.controller.apply_segmentation(result, job.image_name)
            text = ""
            if labels is not None:
                self.controls.reviewed_checkbox.setChecked(False)
                text = tr(
                    "sam3.done" if job.backend == "sam3" else "progress.done",
                    count=result.count,
                    removed=result.removed_count,
                    large=result.large_removed_count,
                    elapsed=format_seconds(result.seconds),
                )
                # Section 3 folds away now that the labels are there.
                show_info(text)
            self.controls.show_progress(None, text=text)
        # The old labels if inference was cancelled, failed or its result was not used.
        self.controller.lock_labels(False)
        self.refresh()

    # --- 4. Fix: the size filter ----------------------------------------------------

    def _show_small_particles(self) -> None:
        small = self.controller.small_particles(self.controls.min_size_spinbox.value())
        self.controls.set_small_particles(small, enabled=self._job is None)

    def remove_small_particles(self) -> int:
        return self.controller.remove_small_particles(self.controls.min_size_spinbox.value())

    # --- 5. Export ----------------------------------------------------------------

    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("dialog.output_dir"), self._start_dir())
        if folder:
            self.controls.output_dir_input.setText(folder)

    def _output_dir(self) -> Path:
        text = self.controls.output_dir_input.text().strip()
        return Path(text).expanduser() if text else self.settings.output_dir()

    def export(self):
        result = self.controller.export(
            self._output_dir(), reviewed=self.controls.reviewed_checkbox.isChecked()
        )
        if result is not None:
            self.navigation.mark_exported()
        return result

    def build_dataset(self):
        return self.controller.build_dataset(self._output_dir())


def _shut_down(
    controller: WorkflowController, fix: FixTools, guide: GuideBox, job: _SegmentationJob | None
) -> None:
    """The panel was closed: stop inference and stop listening to the viewer."""
    fix.detach()  # its buttons are gone
    try:
        guide.deleteLater()  # it may sit on napari's window, which stays
    except RuntimeError:  # deleted with the panel
        pass
    if job is not None:
        job.cancel.set()
        try:
            controller.lock_labels(False)
        except RuntimeError:  # the viewer is closing too
            pass
    controller.disconnect()
