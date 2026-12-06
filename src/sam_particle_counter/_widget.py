"""The dock widget napari opens (Plugins > SAM Particle Counter).

It stacks the controller's magicgui widgets in one scrollable dock. The
standalone launcher (``sam-particle-counter``) uses the same widget.
"""

from __future__ import annotations

from qtpy.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from .controller import RoiController


class ParticleCounterWidget(QWidget):
    def __init__(self, napari_viewer, parent: QWidget | None = None):
        super().__init__(parent)
        self.viewer = napari_viewer
        self.controller = RoiController(napari_viewer, dialog_parent=self)

        sections = QWidget()
        sections_layout = QVBoxLayout(sections)
        for magic_widget in (
            self.controller.crop_to_roi_widget,
            self.controller.run_sam2_auto_on_active_widget,
            self.controller.create_prompt_points_layer_widget,
            self.controller.run_sam2_point_prompt_widget,
            self.controller.export_segmentation_artifacts_widget,
            self.controller.clear_current_image_layers_widget,
            self.controller.reopen_exported_analysis_widget,
            self.controller.build_ml_dataset_widget,
        ):
            sections_layout.addWidget(magic_widget.native)
        sections_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sections)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)
