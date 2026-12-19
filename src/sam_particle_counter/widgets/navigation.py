"""What to do next, chosen from the actual state of the layers and the panel.

Nothing about the guide is stored ("which step are we on"); the next step is
worked out again each time from what is there, so the guide stays right
when the steps are done in another order, in napari itself, or undone. The
one thing kept is what was last exported, to tell whether it has changed
since.

The choice sets both the guide's text (:mod:`.guide`) and the button that
is marked as the one to press (:meth:`.controls.PanelControls.recommend`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QObject, QTimer

from ..controller import Stage
from ..i18n import MODEL_NAMES, tr
from .controls import SECTION_SETTINGS

if TYPE_CHECKING:
    from .._widget import ParticleCounterWidget


class WorkflowNavigation(QObject):
    """Updates the guide's text and the marked button."""

    def __init__(self, widget: "ParticleCounterWidget"):
        super().__init__(widget)
        self.widget = widget
        self.controller = widget.controller
        self.controls = widget.controls
        self.exported_signature: tuple | None = None
        # Changes often come several at a time; update once, after them.
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(0)
        self.timer.timeout.connect(self.refresh)

        c = self.controls
        for section in c.sections.values():
            section.toggled.connect(self.schedule)
        c.reviewed_checkbox.toggled.connect(self.schedule)
        c.model_combo.currentIndexChanged.connect(self.schedule)
        c.output_dir_input.textChanged.connect(self.schedule)

    def schedule(self, *_: Any) -> None:
        self.timer.start()

    # --- Exported or not ----------------------------------------------------------

    def signature(self) -> tuple | None:
        """What the export depends on; when it changes, the image needs exporting again."""
        if self.controller.labels_layer() is None:
            return None
        return (
            self.controller.names.image,
            self.controller.labels_version,
            self.controls.reviewed_checkbox.isChecked(),
            self.controls.output_dir_input.text().strip(),
        )

    def mark_exported(self) -> None:
        self.exported_signature = self.signature()
        self.schedule()

    # --- The next step --------------------------------------------------------------

    def next_step(self) -> tuple[str, tuple[str, ...], dict[str, Any]]:
        """(which guide text, buttons to mark, values for the text)."""
        controller = self.controller
        backend = self.controls.model_combo.currentData()
        if self.widget.is_running():
            return "running", (), {"model": MODEL_NAMES[backend]}
        stage = controller.stage()
        if stage == Stage.NO_IMAGE:
            return "open_image", ("open_image_button",), {}
        if self.controls.sections[SECTION_SETTINGS].is_expanded():
            return "settings", (), {}
        if stage == Stage.IMAGE:
            if not controller.has_rectangle():
                return "draw_roi", (), {"layer": controller.names.roi}
            return "crop", ("crop_button",), {}
        if stage == Stage.CROPPED:
            guide = "run_sam3" if backend == "sam3" else "run"
            return guide, ("run_button",), {}
        # Nothing changed since the export: on to the next image.
        signature = self.signature()
        if signature is not None and signature == self.exported_signature:
            return "exported", ("close_image_button",), {}
        return "fix", ("export_button",), {}

    def refresh(self) -> str:
        key, buttons, values = self.next_step()
        self.widget.guide.set_message(tr(f"guide.{key}", **values))
        self.controls.recommend(*buttons)
        return key
