"""The settings file: defaults the user can change, in YAML (no napari).

The built-in recommended values are :data:`DEFAULT_SETTINGS`. A settings
file only overrides the keys written in it, so a missing key, or a value
that cannot be used, keeps the recommended value (the latter with a
warning).

Where the settings file is looked for:

1. ``sam_particle_counter.yaml`` in the folder the app was started from
   (the launchers in setup/ start it in the repository folder). If it does
   not exist but ``sam_particle_counter.example.yaml`` does, the example is
   copied to it; the repository commits only the example, so everyone's
   own settings stay out of it.
2. ``config.yaml`` in the user's settings folder, for example when napari
   was started somewhere else and the panel opened from its Plugins menu.
"""

from __future__ import annotations

import copy
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import platformdirs
import yaml

from .i18n import LANGUAGE_AUTO, LANGUAGES
from .sam3_model import Sam3Params
from .segmentation import PARAMETER_NAMES, PARAMETER_RANGES, AutoParams

APP_NAME = "sam-particle-counter"
PROJECT_SETTINGS_NAME = "sam_particle_counter.yaml"
EXAMPLE_SETTINGS_NAME = "sam_particle_counter.example.yaml"
USER_SETTINGS_NAME = "config.yaml"
# Brush size in "4. Fix by hand", in pixels (minimum, maximum).
BRUSH_SIZE_RANGE = (1, 200)
# Size filter in "4. Fix by hand", in % of the median area (minimum, maximum).
MIN_SIZE_PERCENT_RANGE = (1, 100)
# The SAM2 parameters are shown with two decimals in the panel.
DECIMALS = 2

_PARAMS = AutoParams()
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "segmentation": {"model": "sam2"},
    "sam2": {name: getattr(_PARAMS, name) for name in PARAMETER_NAMES},
    "sam3": asdict(Sam3Params()),
    # 25 %: on the two example photos, 20 to 35 % removed every speck and no cone.
    "fix": {"min_size_percent": 25, "brush_size": 10},  # brush: napari's default
    "export": {"output_dir": "outputs"},
    "display": {"show_guide": True, "language": LANGUAGE_AUTO},
}

# The YAML is written from this template so that its comments are kept.
SETTINGS_TEMPLATE = """\
# SAM Particle Counter settings
# Only the keys written here override the built-in recommended values.
# Delete a key (or press "Reset to Recommended Values" in "6. Settings") to go
# back to the recommended value. After editing, press "Reload" in the panel.

segmentation:
  # Choose sam2 (automatic) or sam3 (text prompt, requires facebook/sam3 access).
  model: {model}

sam2:
  # Starting values for the SAM2 parameters in section 3.
  # Points along each side of the grid SAM2 tries (8 to 128).
  points_per_side: {points_per_side}
  # Masks SAM2 rates below this quality are dropped (0 to 1).
  pred_iou_thresh: {pred_iou_thresh}
  # Masks whose outline changes a lot with the cut-off are dropped (0 to 1).
  stability_score_thresh: {stability_score_thresh}
  # Also run on 2 x 2 (and smaller) tiles of the image (0 to 3).
  # 0 runs on the whole image only and is about 5 times faster.
  crop_n_layers: {crop_n_layers}
  # Divide the points per side by this on each tile layer (1 to 4).
  crop_n_points_downscale_factor: {crop_n_points_downscale_factor}
  # Masks covering more than this share of the cropped image are dropped
  # first, such as the paper background (0.01 to 1; 1 keeps every mask).
  max_area_fraction: {max_area_fraction}
  # Drop a mask that lies inside, or mostly over, a better one (true or false).
  deduplicate_masks: {deduplicate_masks}
  # A mask counts as inside another when this share of it is covered (0 to 1).
  contain_thresh: {contain_thresh}
  # Two masks overlapping at least this much (IoU) are duplicates (0 to 1).
  iou_thresh: {iou_thresh}

sam3:
  # Describe the particles with a short English phrase.
  prompt: {prompt}
  # Minimum detection score and per-pixel mask threshold (0 to 1).
  threshold: {threshold}
  mask_threshold: {mask_threshold}

fix:
  # Starting value of the size filter in "4. Fix by hand": particles smaller than
  # this percentage of the median area can be removed together (1 to 100).
  min_size_percent: {min_size_percent}
  # Brush size in "4. Fix by hand", in pixels (1 to 200).
  brush_size: {brush_size}

export:
  # Folder the analyses are exported to. A relative path is resolved against
  # the folder the app was started from.
  output_dir: {output_dir}

display:
  # Show the box that explains the next step (true or false).
  show_guide: {show_guide}
  # Language of the panel: auto (the computer's language), en (English) or
  # ja (Japanese). Takes effect when the panel is opened again.
  language: {language}
"""


@dataclass(slots=True)
class LoadedSettings:
    """The settings read, where they came from, and what was ignored and why."""

    values: dict[str, dict[str, Any]]
    path: Path
    warnings: list[str] = field(default_factory=list)

    def auto_params(self) -> AutoParams:
        return params_from_settings(self.values)


def default_settings() -> dict[str, dict[str, Any]]:
    return copy.deepcopy(DEFAULT_SETTINGS)


def params_from_settings(values: dict[str, dict[str, Any]]) -> AutoParams:
    return AutoParams(**values["sam2"])


def params_to_settings(params: AutoParams) -> dict[str, Any]:
    return {name: getattr(params, name) for name in PARAMETER_NAMES}


# --- Where the file is --------------------------------------------------------


def user_settings_path() -> Path:
    return Path(platformdirs.user_config_dir(APP_NAME, appauthor=False)) / USER_SETTINGS_NAME


def find_settings_path(base_dir: str | Path | None = None) -> Path:
    """The settings file to use (it may not exist yet)."""
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    project = base / PROJECT_SETTINGS_NAME
    if project.is_file():
        return project
    example = base / EXAMPLE_SETTINGS_NAME
    if example.is_file():
        try:
            shutil.copyfile(example, project)
            return project
        except OSError:
            pass
    return user_settings_path()


# --- Reading and checking -------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validated_parameter(name: str, value: Any) -> Any:
    if name == "deduplicate_masks":
        if not isinstance(value, bool):
            raise ValueError(f"expected true or false, got {value!r}")
        return value
    low, high, step = PARAMETER_RANGES[name]
    if isinstance(step, int):
        return _whole_number(value, low, high)
    # The range check also turns away .inf and .nan.
    if not _is_number(value) or not low <= value <= high:
        raise ValueError(f"expected a number from {low:g} to {high:g}, got {value!r}")
    return round(float(value), DECIMALS)


def _whole_number(value: Any, low: int, high: int) -> int:
    # The range is checked before int(), which fails on .inf with OverflowError.
    if not _is_number(value) or not low <= value <= high or value != int(value):
        raise ValueError(f"expected a whole number from {low} to {high}, got {value!r}")
    return int(value)


def _validated(section: str, key: str, value: Any) -> Any:
    if section == "segmentation":
        if value not in ("sam2", "sam3"):
            raise ValueError(f"expected sam2 or sam3, got {value!r}")
        return value
    if section == "sam3":
        if key == "prompt":
            if not isinstance(value, str) or not value.strip() or len(value.splitlines()) != 1:
                raise ValueError("expected a non-empty phrase on one line")
            return value.strip()
        if not _is_number(value) or not 0 <= value <= 1:
            raise ValueError(f"expected a number from 0 to 1, got {value!r}")
        return round(float(value), DECIMALS)
    if section == "sam2":
        return _validated_parameter(key, value)
    if (section, key) == ("fix", "min_size_percent"):
        return _whole_number(value, *MIN_SIZE_PERCENT_RANGE)
    if (section, key) == ("fix", "brush_size"):
        return _whole_number(value, *BRUSH_SIZE_RANGE)
    if (section, key) == ("export", "output_dir"):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"expected a folder path, got {value!r}")
        return value.strip()
    if (section, key) == ("display", "show_guide"):
        if not isinstance(value, bool):
            raise ValueError(f"expected true or false, got {value!r}")
        return value
    if (section, key) == ("display", "language"):
        choices = (LANGUAGE_AUTO, *LANGUAGES)
        if value not in choices:
            raise ValueError(f"expected one of {', '.join(choices)}, got {value!r}")
        return value
    raise ValueError("unknown key")


def merge_settings(raw: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Lay the YAML's values over the recommended ones; unusable values stay recommended."""
    values = default_settings()
    warnings: list[str] = []
    if raw is None:
        return values, warnings
    if not isinstance(raw, dict):
        return values, ["the file does not contain a YAML mapping; using the recommended values"]
    for section, entries in raw.items():
        if section not in values:
            warnings.append(f"unknown section '{section}' ignored")
            continue
        if entries is None:  # a section with every key commented out
            continue
        if not isinstance(entries, dict):
            warnings.append(f"'{section}' must be a mapping; using the recommended values")
            continue
        for key, value in entries.items():
            if key not in values[section]:
                warnings.append(f"unknown key '{section}.{key}' ignored")
                continue
            try:
                values[section][key] = _validated(section, key, value)
            except ValueError as error:
                warnings.append(f"'{section}.{key}': {error}; using the recommended value")
    return values, warnings


def load_settings(path: str | Path) -> LoadedSettings:
    path = Path(path)
    if not path.is_file():
        return LoadedSettings(default_settings(), path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        return LoadedSettings(default_settings(), path, [f"could not read {path.name}: {error}"])
    values, warnings = merge_settings(raw)
    return LoadedSettings(values, path, warnings)


# --- Writing --------------------------------------------------------------------


def render_settings(values: dict[str, dict[str, Any]]) -> str:
    """The settings as YAML text, with the comments."""

    def scalar(value: Any) -> str:
        # Quoted when YAML needs it (a leading "#", ": " ...); never folded onto a second line.
        text = yaml.safe_dump(value, default_flow_style=True, width=10**9, allow_unicode=True)
        return text.splitlines()[0]

    def number(value: Any) -> str:
        return str(value) if isinstance(value, bool) or isinstance(value, int) else f"{value:g}"

    sam2 = {
        name: ("true" if value else "false") if isinstance(value, bool) else number(value)
        for name, value in values["sam2"].items()
    }
    display = values["display"]
    return SETTINGS_TEMPLATE.format(
        **sam2,
        model=values["segmentation"]["model"],
        prompt=scalar(values["sam3"]["prompt"]),
        threshold=number(values["sam3"]["threshold"]),
        mask_threshold=number(values["sam3"]["mask_threshold"]),
        min_size_percent=int(values["fix"]["min_size_percent"]),
        brush_size=int(values["fix"]["brush_size"]),
        output_dir=scalar(values["export"]["output_dir"]),
        show_guide="true" if display["show_guide"] else "false",
        language=display["language"],
    )


def write_settings(path: str | Path, values: dict[str, dict[str, Any]]) -> Path | None:
    """Write the settings; an existing file is kept as ``<name>.bak``, whose path is returned."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.is_file():
        backup = path.with_name(path.name + ".bak")
        shutil.copyfile(path, backup)
    path.write_text(render_settings(values), encoding="utf-8")
    return backup


def resolve_output_dir(value: str, base_dir: str | Path | None = None) -> Path:
    """The settings' output_dir as an absolute path."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path(base_dir) if base_dir is not None else Path.cwd()) / path
    return path.resolve()
