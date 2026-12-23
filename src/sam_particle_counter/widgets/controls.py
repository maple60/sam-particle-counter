"""The panel's Qt controls: create them, lay them out, enable them by stage.

Nothing here touches napari layers; :mod:`.._widget` connects the buttons to
the controller.
"""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..controller import Stage
from ..i18n import LANGUAGES, MODEL_NAMES, tr
from ..sam3_model import Sam3Params
from ..segmentation import PARAMETER_NAMES, PARAMETER_RANGES, AutoParams
from ..settings import (
    BRUSH_SIZE_RANGE,
    DEFAULT_SETTINGS,
    LANGUAGE_AUTO,
    MIN_SIZE_PERCENT_RANGE,
)

# Sections of the panel, in workflow order.
SECTION_IMAGE = "image"
SECTION_ROI = "roi"
SECTION_SEGMENT = "segment"
SECTION_FIX = "fix"
SECTION_EXPORT = "export"
SECTION_SETTINGS = "settings"
# The sections to open when the workflow reaches a stage.
STAGE_SECTIONS = {
    Stage.NO_IMAGE: (SECTION_IMAGE,),
    Stage.IMAGE: (SECTION_ROI,),
    Stage.CROPPED: (SECTION_SEGMENT,),
    Stage.SEGMENTED: (SECTION_FIX, SECTION_EXPORT),
}

# napari's modes of the labels layer, as buttons in "4. Fix by hand" (two rows).
FIX_TOOLS = ("pan_zoom", "paint", "polygon", "fill", "erase", "pick")
FIX_TOOL_COLUMNS = 3
MAX_LABEL = 2**31 - 1  # the labels are int32

# Narrower than this, the hints wrap into tall columns.
MIN_DOCK_WIDTH = 340

# Buttons the guide can point at as the next thing to press (see recommend()).
NAVIGATION_BUTTONS = (
    "open_image_button",
    "crop_button",
    "run_button",
    "export_button",
    "close_image_button",
)
NEXT_ACTION_STYLE = (
    'QPushButton[nextAction="true"]:enabled {'
    " border: 2px solid #4ba3ff; background-color: rgba(75, 163, 255, 40);"
    " font-weight: 600; }"
)


class CollapsibleSection(QWidget):
    """A section that opens and closes when its title is clicked."""

    toggled = Signal(bool)

    def __init__(self, title: str, content: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.button = QToolButton()
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        font = self.button.font()
        font.setBold(True)
        self.button.setFont(font)
        self.button.setStyleSheet("QToolButton { border: none; }")
        self.button.toggled.connect(self._on_toggled)

        self.content = content
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.button)
        layout.addWidget(content)
        self._on_toggled(False)

    def is_expanded(self) -> bool:
        return self.button.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        self.button.setChecked(expanded)

    def _on_toggled(self, expanded: bool) -> None:
        self.button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.content.setVisible(expanded)
        self.toggled.emit(expanded)


def hint(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: gray;")
    return label


class ParameterControls(QWidget):
    """One input per SAM2 parameter, each with its explanation as a tooltip."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.inputs: dict[str, Any] = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for name in PARAMETER_NAMES:
            if name == "deduplicate_masks":
                widget: Any = QCheckBox()
            else:
                low, high, step = PARAMETER_RANGES[name]
                if isinstance(step, int):
                    widget = QSpinBox()
                else:
                    widget = QDoubleSpinBox()
                    widget.setDecimals(2)
                widget.setRange(low, high)
                widget.setSingleStep(step)
            tooltip = tr(f"param.{name}.tip")
            widget.setToolTip(tooltip)
            label = QLabel(tr(f"param.{name}"))
            label.setToolTip(tooltip)
            layout.addRow(label, widget)
            self.inputs[name] = widget
        self.inputs["deduplicate_masks"].toggled.connect(self._update_enabled)
        # What Reset to Defaults goes back to: the settings file's values.
        self.defaults = AutoParams()
        self.reset_button = QPushButton(tr("param.reset"))
        self.reset_button.setToolTip(tr("param.reset.tip"))
        self.reset_button.clicked.connect(lambda: self.set_value(self.defaults))
        layout.addRow(self.reset_button)
        self.set_value(self.defaults)

    def value(self) -> AutoParams:
        values: dict[str, Any] = {}
        for name, widget in self.inputs.items():
            values[name] = widget.isChecked() if isinstance(widget, QCheckBox) else widget.value()
        return AutoParams(**values)

    def set_value(self, params: AutoParams) -> None:
        for name, widget in self.inputs.items():
            value = getattr(params, name)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            else:
                widget.setValue(value)
        self._update_enabled()

    def _update_enabled(self, *_: Any) -> None:
        dedupe = self.inputs["deduplicate_masks"].isChecked()
        for name in ("contain_thresh", "iou_thresh"):
            self.inputs[name].setEnabled(dedupe)


class Sam3Controls(QWidget):
    """Text and confidence thresholds for one SAM 3 prediction."""

    def __init__(self) -> None:
        super().__init__()
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("brown objects")
        form.addRow(tr("sam3.prompt"), self.prompt)
        self.threshold = QDoubleSpinBox()
        self.mask_threshold = QDoubleSpinBox()
        for name, widget in (("threshold", self.threshold), ("mask_threshold", self.mask_threshold)):
            widget.setRange(0, 1)
            widget.setSingleStep(0.05)
            widget.setToolTip(tr(f"sam3.{name}.tip"))
            form.addRow(tr(f"sam3.{name}"), widget)
        form.addRow(hint(tr("sam3.hint")))
        self.set_value(Sam3Params())

    def value(self) -> Sam3Params:
        return Sam3Params(
            self.prompt.text().strip(), self.threshold.value(), self.mask_threshold.value()
        )

    def set_value(self, params: Sam3Params) -> None:
        self.prompt.setText(params.prompt)
        self.threshold.setValue(params.threshold)
        self.mask_threshold.setValue(params.mask_threshold)


class PanelControls:
    """All controls of the panel. Create with ``PanelControls()``, then ``create_layout()``."""

    def __init__(self) -> None:
        # 1. Image
        self.open_image_button = QPushButton(tr("open_image"))
        self.reopen_button = QPushButton(tr("reopen"))
        self.reopen_button.setToolTip(tr("reopen.tip"))
        self.image_label = QLabel(tr("image.none"))
        self.image_label.setWordWrap(True)
        self.close_image_button = QPushButton(tr("close_image"))
        self.close_image_button.setToolTip(tr("close_image.tip"))
        # 2. ROI
        self.roi_hint = hint()
        self.crop_button = QPushButton(tr("crop"))
        # 3. Find particles
        self.model_combo = QComboBox()
        for backend in MODEL_NAMES:
            self.model_combo.addItem(tr(f"model.{backend}"), backend)
        self.run_button = QPushButton()
        self.cancel_button = QPushButton(tr("cancel"))
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_label = QLabel()
        self.progress_label.setWordWrap(True)
        self.parameters = ParameterControls()
        self.parameters_section = CollapsibleSection(tr("section.parameters"), self.parameters)
        self.sam3_parameters = Sam3Controls()
        self.model_combo.currentIndexChanged.connect(self._update_model)
        # 4. Fix
        self.min_size_spinbox = QSpinBox()
        self.min_size_spinbox.setRange(*MIN_SIZE_PERCENT_RANGE)
        self.min_size_spinbox.setSuffix(tr("filter.min_size.suffix"))
        self.min_size_spinbox.setValue(DEFAULT_SETTINGS["fix"]["min_size_percent"])
        self.min_size_spinbox.setToolTip(tr("filter.min_size.tip"))
        self.remove_small_button = QPushButton()
        self.remove_small_button.setToolTip(tr("filter.remove.tip"))
        self.set_small_particles(None)
        self.fix_hint = hint()
        self.tool_buttons = {mode: QPushButton(tr(f"tool.{mode}")) for mode in FIX_TOOLS}
        # Exclusive: one tool at a time, like napari's mode buttons.
        self.tool_group = QButtonGroup()
        for mode, button in self.tool_buttons.items():
            button.setCheckable(True)
            button.setToolTip(tr(f"tool.{mode}.tip"))
            self.tool_group.addButton(button)
        self.label_spinbox = QSpinBox()
        self.label_spinbox.setRange(0, MAX_LABEL)
        self.label_spinbox.setToolTip(tr("fix.label.tip"))
        self.new_particle_button = QPushButton(tr("fix.new_particle"))
        self.new_particle_button.setToolTip(tr("fix.new_particle.tip"))
        self.brush_spinbox = QSpinBox()
        self.brush_spinbox.setRange(*BRUSH_SIZE_RANGE)
        self.brush_spinbox.setSuffix(" px")
        self.brush_spinbox.setValue(DEFAULT_SETTINGS["fix"]["brush_size"])
        self.undo_button = QPushButton(tr("fix.undo"))
        self.undo_button.setToolTip(tr("fix.undo.tip"))
        self.redo_button = QPushButton(tr("fix.redo"))
        self.redo_button.setToolTip(tr("fix.redo.tip"))
        self.count_label = QLabel()
        # 5. Export
        self.output_dir_input = QLineEdit()
        self.browse_button = QPushButton(tr("browse"))
        self.reviewed_checkbox = QCheckBox(tr("export.reviewed"))
        self.reviewed_checkbox.setToolTip(tr("export.reviewed.tip"))
        self.export_button = QPushButton(tr("export"))
        self.dataset_button = QPushButton(tr("dataset"))
        self.dataset_button.setToolTip(tr("dataset.tip"))
        # 6. Settings
        self.settings_path_label = hint()
        self.save_defaults_button = QPushButton(tr("settings.save"))
        self.save_defaults_button.setToolTip(tr("settings.save.tip"))
        self.open_settings_button = QPushButton(tr("settings.open"))
        self.open_settings_button.setToolTip(tr("settings.open.tip"))
        self.reload_settings_button = QPushButton(tr("settings.reload"))
        self.reload_settings_button.setToolTip(tr("settings.reload.tip"))
        self.reset_settings_button = QPushButton(tr("settings.reset"))
        self.reset_settings_button.setToolTip(tr("settings.reset.tip"))
        self.language_combo = QComboBox()
        self.language_combo.addItem(tr("settings.language.auto"), LANGUAGE_AUTO)
        for code, name in LANGUAGES.items():
            self.language_combo.addItem(name, code)
        self.language_combo.setToolTip(tr("settings.language.tip"))
        # Above the sections
        self.show_guide_checkbox = QCheckBox(tr("show_guide"))
        self.show_guide_checkbox.setToolTip(tr("show_guide.tip"))
        self.show_guide_checkbox.setChecked(True)
        for name in NAVIGATION_BUTTONS:
            getattr(self, name).setStyleSheet(NEXT_ACTION_STYLE)
        self.sections: dict[str, CollapsibleSection] = {}
        self.show_progress(None)

    def create_layout(self) -> QVBoxLayout:
        image = QWidget()
        image_layout = QVBoxLayout(image)
        open_row = QHBoxLayout()
        open_row.addWidget(self.open_image_button)
        open_row.addWidget(self.reopen_button)
        image_layout.addLayout(open_row)
        image_layout.addWidget(self.image_label)
        image_layout.addWidget(self.close_image_button)

        roi = QWidget()
        roi_layout = QVBoxLayout(roi)
        roi_layout.addWidget(self.roi_hint)
        roi_layout.addWidget(self.crop_button)

        segment = QWidget()
        segment_layout = QVBoxLayout(segment)
        model_form = QFormLayout()
        model_form.addRow(tr("model"), self.model_combo)
        segment_layout.addLayout(model_form)
        segment_layout.addWidget(self.sam3_parameters)
        run_row = QHBoxLayout()
        run_row.addWidget(self.run_button, stretch=1)
        run_row.addWidget(self.cancel_button)
        segment_layout.addLayout(run_row)
        segment_layout.addWidget(self.progress_bar)
        segment_layout.addWidget(self.progress_label)
        segment_layout.addWidget(self.parameters_section)
        self._update_model()

        fix = QWidget()
        fix_layout = QVBoxLayout(fix)
        filter_form = QFormLayout()
        min_size_text = QLabel(tr("filter.min_size"))
        min_size_text.setToolTip(tr("filter.min_size.tip"))
        filter_form.addRow(min_size_text, self.min_size_spinbox)
        fix_layout.addLayout(filter_form)
        fix_layout.addWidget(self.remove_small_button)
        fix_layout.addWidget(self.fix_hint)
        tools = QGridLayout()
        for index, button in enumerate(self.tool_buttons.values()):
            tools.addWidget(button, index // FIX_TOOL_COLUMNS, index % FIX_TOOL_COLUMNS)
        fix_layout.addLayout(tools)
        form = QFormLayout()
        label_row = QHBoxLayout()
        label_row.addWidget(self.label_spinbox, stretch=1)
        label_row.addWidget(self.new_particle_button)
        label_text = QLabel(tr("fix.label"))
        label_text.setToolTip(tr("fix.label.tip"))
        form.addRow(label_text, label_row)
        form.addRow(tr("fix.brush"), self.brush_spinbox)
        fix_layout.addLayout(form)
        history_row = QHBoxLayout()
        history_row.addWidget(self.undo_button)
        history_row.addWidget(self.redo_button)
        fix_layout.addLayout(history_row)
        fix_layout.addWidget(self.count_label)

        export = QWidget()
        export_layout = QVBoxLayout(export)
        export_layout.addWidget(QLabel(tr("export.dir")))
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.output_dir_input, stretch=1)
        folder_row.addWidget(self.browse_button)
        export_layout.addLayout(folder_row)
        export_layout.addWidget(self.reviewed_checkbox)
        export_layout.addWidget(self.export_button)
        export_layout.addWidget(self.dataset_button)

        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.addWidget(self.settings_path_label)
        settings_layout.addWidget(self.save_defaults_button)
        file_row = QHBoxLayout()
        file_row.addWidget(self.open_settings_button)
        file_row.addWidget(self.reload_settings_button)
        settings_layout.addLayout(file_row)
        settings_layout.addWidget(self.reset_settings_button)
        language_form = QFormLayout()
        language_text = QLabel(tr("settings.language"))
        language_text.setToolTip(tr("settings.language.tip"))
        language_form.addRow(language_text, self.language_combo)
        settings_layout.addLayout(language_form)

        self.sections = {
            SECTION_IMAGE: CollapsibleSection(tr("section.image"), image),
            SECTION_ROI: CollapsibleSection(tr("section.roi"), roi),
            SECTION_SEGMENT: CollapsibleSection(tr("section.segment"), segment),
            SECTION_FIX: CollapsibleSection(tr("section.fix"), fix),
            SECTION_EXPORT: CollapsibleSection(tr("section.export"), export),
            SECTION_SETTINGS: CollapsibleSection(tr("section.settings"), settings),
        }
        body = QWidget()
        body_layout = QVBoxLayout(body)
        for section in self.sections.values():
            body_layout.addWidget(section)
        body_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Open the dock wide enough for every section, closed ones included.
        sections = [*self.sections.values(), self.parameters_section]
        for section in sections:
            section.content.setVisible(True)
        scroll.setMinimumWidth(
            max(body.sizeHint().width(), MIN_DOCK_WIDTH)
            + scroll.verticalScrollBar().sizeHint().width()
        )
        for section in sections:
            section.content.setVisible(section.is_expanded())

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.show_guide_checkbox)
        layout.addWidget(scroll, stretch=1)
        return layout

    def open_sections(self, *keys: str) -> None:
        """Open these sections and close the others."""
        for key, section in self.sections.items():
            section.set_expanded(key in keys)

    def set_model(self, backend: str) -> None:
        self.model_combo.setCurrentIndex(self.model_combo.findData(backend))

    def _update_model(self) -> None:
        backend = self.model_combo.currentData()
        self.parameters_section.setVisible(backend == "sam2")
        self.sam3_parameters.setVisible(backend == "sam3")
        self.run_button.setText(tr("run", model=MODEL_NAMES[backend]))
        self.show_progress(None)

    def set_stage(self, stage: Stage, busy: bool) -> None:
        """Enable what can be done at ``stage``; while a model runs, only Cancel."""
        idle = not busy
        self.open_image_button.setEnabled(idle)
        self.reopen_button.setEnabled(idle)
        self.close_image_button.setEnabled(idle and stage >= Stage.IMAGE)
        self.crop_button.setEnabled(idle and stage >= Stage.IMAGE)
        self.run_button.setEnabled(idle and stage >= Stage.CROPPED)
        self.parameters.setEnabled(idle)
        self.model_combo.setEnabled(idle)
        self.sam3_parameters.setEnabled(idle)
        self.sections[SECTION_SETTINGS].setEnabled(idle)
        self.cancel_button.setVisible(busy)
        self.export_button.setEnabled(idle and stage >= Stage.SEGMENTED)
        self.dataset_button.setEnabled(idle)
        fixing = idle and stage >= Stage.SEGMENTED
        for widget in (
            self.min_size_spinbox,
            *self.tool_buttons.values(),
            self.label_spinbox,
            self.new_particle_button,
            self.brush_spinbox,
            self.undo_button,
            self.redo_button,
        ):
            widget.setEnabled(fixing)

    def recommend(self, *names: str) -> None:
        """Mark the buttons to press next (a disabled button is not marked)."""
        for name in NAVIGATION_BUTTONS:
            button = getattr(self, name)
            active = name in names
            if button.property("nextAction") == active:
                continue
            button.setProperty("nextAction", active)
            # Apply the changed property to the style sheet.
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def recommended(self) -> list[str]:
        return [name for name in NAVIGATION_BUTTONS if getattr(self, name).property("nextAction")]

    def show_language(self, language: str) -> None:
        """Select ``language`` in the list without saving it."""
        index = self.language_combo.findData(language)
        if index >= 0:
            self.language_combo.blockSignals(True)
            self.language_combo.setCurrentIndex(index)
            self.language_combo.blockSignals(False)

    def set_tool(self, mode: str) -> None:
        """Show ``mode`` as the chosen tool; no button for a mode without one."""
        button = self.tool_buttons.get(mode)
        if button is not None:
            button.setChecked(True)
            return
        self.tool_group.setExclusive(False)  # an exclusive group cannot be all unchecked
        for other in self.tool_buttons.values():
            other.setChecked(False)
        self.tool_group.setExclusive(True)

    def chosen_tool(self) -> str | None:
        for mode, button in self.tool_buttons.items():
            if button.isChecked():
                return mode
        return None

    def set_image(self, name: str | None, shape_hw: tuple[int, ...] | None = None) -> None:
        if name is None:
            self.image_label.setText(tr("image.none"))
        else:
            self.image_label.setText(
                tr("image.current", name=name, height=shape_hw[0], width=shape_hw[1])
            )

    def set_counts(self, counts: tuple[int, int] | None, backend: str) -> None:
        if counts is None:
            self.count_label.setText("")
        else:
            self.count_label.setText(
                tr("fix.count", count=counts[0], model=MODEL_NAMES[backend], automatic=counts[1])
            )

    def set_small_particles(self, small: tuple[int, float] | None, enabled: bool = False) -> None:
        """Say on the button how many particles the size filter would remove, and below what area."""
        count, min_area = small or (0, 0.0)
        key = "filter.remove" if count else "filter.none" if small else "filter.remove.idle"
        self.remove_small_button.setText(tr(key, count=count, area=f"{min_area:,.0f}"))
        self.remove_small_button.setEnabled(enabled and count > 0)

    def show_progress(self, done: int | None, total: int = 0, text: str = "") -> None:
        """``done`` None hides the bar; ``total`` 0 shows a busy bar of unknown length."""
        self.progress_bar.setVisible(done is not None)
        if done is not None:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(done if total else 0)
        self.progress_label.setText(text)
        self.progress_label.setVisible(bool(text))
