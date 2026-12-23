"""Section 6: read and save the settings file, and put its values in the panel."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import QUrl
from qtpy.QtGui import QDesktopServices

from ..i18n import choose_language, tr
from ..sam3_model import Sam3Params
from ..settings import (
    LoadedSettings,
    default_settings,
    find_settings_path,
    load_settings,
    params_from_settings,
    params_to_settings,
    resolve_output_dir,
    write_settings,
)
from .controls import PanelControls


def settings_language(path: str | Path) -> str:
    """``display.language`` of the settings file (``auto`` if it says nothing)."""
    return str(load_settings(path).values["display"]["language"])


class PanelSettings:
    """Loading, reloading and saving the defaults, and going back to the recommended ones."""

    def __init__(
        self,
        controls: PanelControls,
        path: str | Path | None = None,
        base_dir: str | Path | None = None,
    ):
        self.controls = controls
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        self.path = self.resolve_path(path, self.base_dir)
        self.loaded: LoadedSettings | None = None

    @staticmethod
    def resolve_path(path: str | Path | None, base_dir: str | Path | None = None) -> Path:
        """The settings file to use (looked for when not given)."""
        if path is not None:
            return Path(path)
        return find_settings_path(base_dir)

    # --- Reading --------------------------------------------------------------------

    def load_and_apply(self) -> LoadedSettings:
        """Read the settings file (or take the recommended values) and fill in the panel."""
        self.loaded = load_settings(self.path)
        self.apply(self.loaded.values)
        self._show_source()
        for message in self.loaded.warnings:
            show_warning(tr("msg.settings_warning", message=message))
        return self.loaded

    def apply(self, values: dict[str, dict[str, Any]]) -> None:
        c = self.controls
        params = params_from_settings(values)
        c.parameters.defaults = params
        c.parameters.set_value(params)
        c.set_model(values["segmentation"]["model"])
        c.sam3_parameters.set_value(Sam3Params(**values["sam3"]))
        c.min_size_spinbox.setValue(int(values["fix"]["min_size_percent"]))
        c.brush_spinbox.setValue(int(values["fix"]["brush_size"]))
        c.output_dir_input.setText(str(self.output_dir(values)))
        c.show_guide_checkbox.setChecked(bool(values["display"]["show_guide"]))
        c.show_language(values["display"]["language"])

    def output_dir(self, values: dict[str, dict[str, Any]] | None = None) -> Path:
        """The settings' output folder, as an absolute path."""
        values = values or self._values()
        return resolve_output_dir(values["export"]["output_dir"], self.base_dir)

    def _show_source(self) -> None:
        if self.path.is_file():
            text = tr("settings.file", path=self.path)
        else:
            text = tr("settings.builtin", path=self.path)
        self.controls.settings_path_label.setText(text)

    def _values(self) -> dict[str, dict[str, Any]]:
        return self.loaded.values if self.loaded is not None else default_settings()

    # --- Saving ---------------------------------------------------------------------

    def current_values(self) -> dict[str, dict[str, Any]]:
        """The panel's values in the settings' form; the language stays as in the file."""
        c = self.controls
        values = copy.deepcopy(self._values())
        values["sam2"] = params_to_settings(c.parameters.value())
        values["segmentation"]["model"] = c.model_combo.currentData()
        sam3 = c.sam3_parameters.value()
        if sam3.prompt:
            values["sam3"] = asdict(sam3)
        values["fix"]["min_size_percent"] = int(c.min_size_spinbox.value())
        values["fix"]["brush_size"] = int(c.brush_spinbox.value())
        output_dir = c.output_dir_input.text().strip()
        previous = values["export"]["output_dir"]
        if output_dir and Path(output_dir).expanduser().resolve() == self.output_dir(values):
            # Unchanged: keep it as written (a relative path stays relative).
            output_dir = previous
        values["export"]["output_dir"] = output_dir or default_settings()["export"]["output_dir"]
        values["display"]["show_guide"] = c.show_guide_checkbox.isChecked()
        return values

    def _write(self, values: dict[str, dict[str, Any]]) -> Path | None | bool:
        """Write ``values``; the backup's path, or False if it could not be written."""
        try:
            return write_settings(self.path, values)
        except OSError as error:
            show_warning(tr("msg.settings_save_failed", error=error))
            return False

    @staticmethod
    def _note(backup: Path | None) -> str:
        return tr("msg.settings_previous", name=backup.name) if backup else ""

    def save_current(self) -> bool:
        """Save the panel's current values as the defaults of the next start."""
        c = self.controls
        if c.model_combo.currentData() == "sam3" and not c.sam3_parameters.value().prompt:
            show_warning(tr("sam3.empty"))
            return False
        backup = self._write(self.current_values())
        if backup is False:
            return False
        self.load_and_apply()
        show_info(tr("msg.settings_saved", path=self.path, note=self._note(backup)))
        return True

    def reload(self) -> None:
        if not self.load_and_apply().warnings:
            show_info(tr("msg.settings_reloaded"))

    def reset_to_defaults(self) -> bool:
        """Write the recommended values (the old file is kept as .bak) and use them."""
        backup = self._write(default_settings())
        if backup is False:
            return False
        self.load_and_apply()
        show_info(tr("msg.settings_restored", note=self._note(backup)))
        return True

    def open_file(self) -> None:
        """Open the settings file in the default editor (created first if needed)."""
        if not self.path.is_file():
            if self._write(default_settings()) is False:
                return
            self.load_and_apply()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))

    def save_language(self, language: str | None) -> bool:
        """Write the chosen language and nothing else (the rest stays as in the file).

        The panel's texts are made when it is built, so it switches when opened again.
        """
        if not language:
            return False
        values = load_settings(self.path).values
        values["display"]["language"] = language
        if self._write(values) is False:
            return False
        if self.loaded is not None:
            self.loaded.values["display"]["language"] = language
        self._show_source()
        # In the language the panel will have.
        show_info(tr("msg.language_saved", language=choose_language(language)))
        return True
