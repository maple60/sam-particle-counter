"""The settings file: reading, checking, writing (no napari)."""

from pathlib import Path

import pytest
import yaml

from sam_particle_counter import settings
from sam_particle_counter.segmentation import AutoParams
from sam_particle_counter.settings import (
    DEFAULT_SETTINGS,
    EXAMPLE_SETTINGS_NAME,
    PROJECT_SETTINGS_NAME,
    find_settings_path,
    load_settings,
    merge_settings,
    params_to_settings,
    render_settings,
    resolve_output_dir,
    write_settings,
)

REPO_EXAMPLE = Path(__file__).parents[1] / EXAMPLE_SETTINGS_NAME


def test_recommended_values_are_the_sam2_defaults():
    loaded = load_settings(Path("does-not-exist.yaml"))
    assert loaded.values == DEFAULT_SETTINGS
    assert loaded.auto_params() == AutoParams()
    assert loaded.warnings == []
    assert loaded.values["segmentation"]["model"] == "sam2"


def test_invalid_model_and_sam3_options_keep_defaults():
    values, warnings = merge_settings(
        {
            "segmentation": {"model": "unknown"},
            "sam3": {"prompt": " ", "threshold": -1, "mask_threshold": float("nan")},
        }
    )
    assert values == DEFAULT_SETTINGS
    assert len(warnings) == 4


def test_committed_example_is_the_recommended_values():
    """The example in the repository says what the app does without a settings file."""
    assert REPO_EXAMPLE.read_text(encoding="utf-8") == render_settings(DEFAULT_SETTINGS)
    assert load_settings(REPO_EXAMPLE).values == DEFAULT_SETTINGS


def test_a_file_overrides_only_the_keys_written_in_it(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "sam2:\n  points_per_side: 32\n  crop_n_layers: 0\nfix:\n  brush_size: 4\n",
        encoding="utf-8",
    )

    loaded = load_settings(path)

    assert loaded.auto_params() == AutoParams(points_per_side=32, crop_n_layers=0)
    assert loaded.values["fix"]["brush_size"] == 4
    assert loaded.values["display"] == DEFAULT_SETTINGS["display"]
    assert loaded.warnings == []


def test_unusable_values_keep_the_recommended_ones_with_a_warning():
    values, warnings = merge_settings(
        {
            "sam2": {
                "points_per_side": 2.5,  # not a whole number
                "pred_iou_thresh": 1.5,  # above 1
                "deduplicate_masks": "yes",  # not true/false
                "score_key": "stability_score",  # not in the file
            },
            "fix": {"brush_size": 0, "min_size_percent": 0},
            "export": {"output_dir": "  "},
            "display": {"show_guide": 1, "language": "fr"},
            "colours": {},
        }
    )

    assert values == DEFAULT_SETTINGS
    assert len(warnings) == 10
    assert any("'sam2.pred_iou_thresh'" in warning for warning in warnings)
    assert any("unknown section 'colours'" in warning for warning in warnings)


@pytest.mark.parametrize("raw", ["just text", "- a\n- list\n", "sam2: 3\n"])
def test_a_file_that_is_not_settings_is_ignored_with_a_warning(tmp_path, raw):
    path = tmp_path / "s.yaml"
    path.write_text(raw, encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.values == DEFAULT_SETTINGS
    assert len(loaded.warnings) == 1


def test_broken_yaml_is_reported(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("sam2: [unclosed\n", encoding="utf-8")
    loaded = load_settings(path)
    assert loaded.values == DEFAULT_SETTINGS
    assert "could not read s.yaml" in loaded.warnings[0]


def test_a_section_with_everything_commented_out_is_fine():
    values, warnings = merge_settings({"sam2": None, "fix": {"brush_size": 7}})
    assert values["sam2"] == DEFAULT_SETTINGS["sam2"]
    assert values["fix"]["brush_size"] == 7
    assert warnings == []


def test_numbers_are_rounded_like_the_panel_and_whole_floats_accepted():
    values, warnings = merge_settings(
        {"sam2": {"pred_iou_thresh": 0.876, "max_area_fraction": 1, "points_per_side": 64.0}}
    )
    assert values["sam2"]["pred_iou_thresh"] == 0.88
    assert values["sam2"]["max_area_fraction"] == 1.0
    assert values["sam2"]["points_per_side"] == 64
    assert isinstance(values["sam2"]["points_per_side"], int)
    assert warnings == []


def test_written_file_reads_back_the_same_and_keeps_a_backup(tmp_path):
    path = tmp_path / "s.yaml"
    values = settings.default_settings()
    values["sam2"] = params_to_settings(
        AutoParams(points_per_side=24, deduplicate_masks=False, iou_thresh=0.55)
    )
    values["export"]["output_dir"] = r"D:\data\# counts: 2026"
    values["display"]["language"] = "ja"

    assert write_settings(path, settings.default_settings()) is None
    backup = write_settings(path, values)

    assert backup == tmp_path / "s.yaml.bak"
    assert load_settings(backup).values == DEFAULT_SETTINGS
    loaded = load_settings(path)
    assert loaded.values == values and loaded.warnings == []
    assert "# Brush size" in path.read_text(encoding="utf-8")


def test_long_and_japanese_paths_stay_on_one_line(tmp_path):
    path = tmp_path / "s.yaml"
    values = settings.default_settings()
    values["export"]["output_dir"] = "C:/Users/someone/Documents/粒の数え上げ/" + "/".join(["a long folder name"] * 10)
    write_settings(path, values)
    assert load_settings(path).values == values
    assert "粒の数え上げ" in path.read_text(encoding="utf-8")


def test_settings_file_is_found_next_to_where_the_app_starts(tmp_path):
    project = tmp_path / PROJECT_SETTINGS_NAME
    # Nothing there: the user's own settings folder.
    assert find_settings_path(tmp_path) == settings.user_settings_path()

    # Only the example: it is copied, and the copy is used from then on.
    (tmp_path / EXAMPLE_SETTINGS_NAME).write_text("fix:\n  brush_size: 3\n", encoding="utf-8")
    assert find_settings_path(tmp_path) == project
    assert load_settings(project).values["fix"]["brush_size"] == 3

    project.write_text("fix:\n  brush_size: 5\n", encoding="utf-8")
    assert find_settings_path(tmp_path) == project
    assert load_settings(project).values["fix"]["brush_size"] == 5


def test_relative_output_folder_is_resolved_against_the_start_folder(tmp_path):
    assert resolve_output_dir("outputs", tmp_path) == (tmp_path / "outputs").resolve()
    absolute = (tmp_path / "elsewhere").resolve()
    assert resolve_output_dir(str(absolute), tmp_path / "ignored") == absolute


def test_rendered_file_is_valid_yaml_with_every_key():
    raw = yaml.safe_load(render_settings(DEFAULT_SETTINGS))
    assert {section: set(entries) for section, entries in raw.items()} == {
        section: set(entries) for section, entries in DEFAULT_SETTINGS.items()
    }


@pytest.mark.parametrize("number", [".inf", "-.inf", ".nan"])
def test_infinite_numbers_are_reported_not_raised(tmp_path, number):
    path = tmp_path / "s.yaml"
    path.write_text(
        f"sam2:\n  points_per_side: {number}\n  iou_thresh: {number}\nfix:\n  brush_size: {number}\n",
        encoding="utf-8",
    )
    loaded = load_settings(path)
    assert loaded.values == DEFAULT_SETTINGS
    assert len(loaded.warnings) == 3
