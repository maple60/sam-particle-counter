"""Section 4: the fix tools of the panel, tied to the labels layer.

The buttons set napari's mode, label number and brush size on the labels
layer, and the panel follows when they change in napari itself (its layer
controls, keyboard shortcuts, or picking a particle's number). A new labels
layer (after SAM2 runs again or an analysis is reopened) is picked up by
:meth:`FixTools.attach`, which the panel calls on every refresh.
"""

from __future__ import annotations

from typing import Any

from ..controller import WorkflowController
from .controls import PanelControls

# Modes that paint with the label number; New Particle keeps one of them.
PAINTING_MODES = ("paint", "polygon", "fill")


class FixTools:
    def __init__(self, controller: WorkflowController, controls: PanelControls):
        self.controller = controller
        self.controls = controls
        self._layer: Any = None
        c = controls
        for mode, button in c.tool_buttons.items():
            button.clicked.connect(lambda _checked=False, mode=mode: self.set_tool(mode))
        c.label_spinbox.valueChanged.connect(self.set_label)
        c.new_particle_button.clicked.connect(self.new_particle)
        c.brush_spinbox.valueChanged.connect(self.set_brush_size)
        c.undo_button.clicked.connect(lambda: self._history("undo"))
        c.redo_button.clicked.connect(lambda: self._history("redo"))

    # --- Following the labels layer -------------------------------------------------

    def attach(self) -> None:
        """Tie the tools to the current labels layer, if it changed."""
        layer = self.controller.labels_layer()
        if layer is self._layer:
            return
        self.detach()
        self._layer = layer
        if layer is None:
            return
        layer.events.mode.connect(self._show_mode)
        layer.events.selected_label.connect(self._show_label)
        layer.events.brush_size.connect(self._show_brush_size)
        # The brush size chosen in the panel carries over to the new layer.
        layer.brush_size = self.controls.brush_spinbox.value()
        self._show_mode()
        self._show_label()

    def detach(self) -> None:
        layer, self._layer = self._layer, None
        if layer is None:
            return
        for event, handler in (
            (layer.events.mode, self._show_mode),
            (layer.events.selected_label, self._show_label),
            (layer.events.brush_size, self._show_brush_size),
        ):
            try:
                event.disconnect(handler)
            except (RuntimeError, TypeError, ValueError):
                pass

    def _show_mode(self, *_: Any) -> None:
        if self._layer is not None:
            self.controls.set_tool(str(self._layer.mode))

    def _show_label(self, *_: Any) -> None:
        if self._layer is not None:
            spinbox = self.controls.label_spinbox
            spinbox.blockSignals(True)
            spinbox.setValue(int(self._layer.selected_label))
            spinbox.blockSignals(False)

    def _show_brush_size(self, *_: Any) -> None:
        if self._layer is not None:
            spinbox = self.controls.brush_spinbox
            spinbox.blockSignals(True)
            spinbox.setValue(int(round(self._layer.brush_size)))
            spinbox.blockSignals(False)

    # --- The panel's buttons ----------------------------------------------------------

    def set_tool(self, mode: str) -> None:
        layer = self._layer
        if layer is None:
            return
        # The mouse acts on the selected layer, and napari refuses to edit a hidden one.
        self.controller.viewer.layers.selection.active = layer
        if mode != "pan_zoom":
            layer.visible = True
        layer.mode = mode
        self._show_mode()  # in case napari refused the mode

    def set_label(self, value: int) -> None:
        if self._layer is not None:
            self._layer.selected_label = int(value)

    def new_particle(self) -> int | None:
        """Switch to a label number no particle has yet, ready to paint."""
        layer = self._layer
        if layer is None:
            return None
        label = int(layer.data.max()) + 1
        layer.selected_label = label
        # Through set_tool even when the mode stays: another layer may be selected.
        mode = str(layer.mode)
        self.set_tool(mode if mode in PAINTING_MODES else "paint")
        return label

    def set_brush_size(self, size: int) -> None:
        if self._layer is not None:
            self._layer.brush_size = int(size)

    def _history(self, action: str) -> None:
        layer = self._layer
        if layer is not None:
            getattr(layer, action)()
