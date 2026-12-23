"""Reading an export folder back, without napari."""

import json
import shutil

import cv2
import numpy as np
import pytest
import yaml

from sam_particle_counter import export, resume


@pytest.fixture
def exported(tmp_path):
    """An export of a 40 x 50 image saved as a file, and that file."""
    rng = np.random.default_rng(2)
    source = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    image = tmp_path / "images" / "sample.png"
    image.parent.mkdir()
    cv2.imwrite(str(image), source)
    sam2 = np.zeros((20, 30), dtype=np.int32)
    sam2[2:6, 2:6], sam2[10:14, 10:14] = 1, 2
    final = sam2.copy()
    final[final == 2] = 0
    result = export.write_export(
        tmp_path / "out",
        image_name="sample",
        source_path=image,
        source_rgb=source,
        cropped_rgb=source[5:25, 10:40],
        cropped_layer_name="sample_cropped",
        auto_labels=sam2,
        final_labels=final,
        auto_layer_name="sample_sam2_auto_labels_original",
        final_layer_name="sample_sam2_auto_labels",
        roi_bbox_yx=[5, 25, 10, 40],
        model_info={"model": "m", "checkpoint": "c.pt", "config": "cfg.yaml"},
        run={
            "sam2_params": {"points_per_side": 32},
            "dedup_removed_count": 3,
            "large_removed_count": 2,
            "device": "cpu",
            "run_at": "2026-12-06T20:00:00+09:00",
        },
    )
    return result.folder, image, sam2, final


def edit_record(folder, change):
    path = folder / "metadata.yaml"
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(yaml.safe_dump(record), encoding="utf-8")


def test_reads_back_what_was_exported(exported):
    folder, image, sam2, final = exported
    for path in (folder, folder / "metadata.yaml"):
        analysis = resume.read_saved_analysis(path)
        assert analysis.folder == folder
        assert analysis.image_name == "sample"
        assert analysis.source_path == image.resolve()
        assert analysis.source_shape_hw == (40, 50)
        assert analysis.roi_bbox_yx == [5, 25, 10, 40]
        assert np.array_equal(analysis.auto_labels, sam2)
        assert np.array_equal(analysis.final_labels, final)
        assert analysis.run == {
            "backend": "sam2",
            "model_info": {"model": "m", "checkpoint": "c.pt", "config": "cfg.yaml"},
            "raw_count": None,
            "sam2_params": {"points_per_side": 32},
            "dedup_removed_count": 3,
            "large_removed_count": 2,
            "device": "cpu",
            "run_at": "2026-12-06T20:00:00+09:00",
            "size_filters": [],
        }
        assert resume.locate_source(analysis) == image.resolve()


def test_a_moved_image_is_found_again_only_if_it_is_the_same_file(exported, tmp_path):
    folder, image, _, _ = exported
    moved = tmp_path / "elsewhere.png"
    shutil.move(image, moved)
    analysis = resume.read_saved_analysis(folder)

    with pytest.raises(resume.MissingSourceImage, match="not found"):
        resume.locate_source(analysis)
    assert resume.locate_source(analysis, moved) == moved

    other = tmp_path / "other.png"
    cv2.imwrite(str(other), np.zeros((40, 50, 3), dtype=np.uint8))
    with pytest.raises(resume.SourceMismatch, match="SHA-256"):
        resume.locate_source(analysis, other)


def test_image_size_is_checked(exported):
    analysis = resume.read_saved_analysis(exported[0])
    resume.check_source_shape(analysis, (40, 50, 3))
    with pytest.raises(resume.SourceMismatch, match="pixels"):
        resume.check_source_shape(analysis, (50, 40, 3))


def test_folders_from_older_versions_are_refused(tmp_path):
    (tmp_path / "run_metadata.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="older version"):
        resume.read_saved_analysis(tmp_path)
    with pytest.raises(ValueError, match="No metadata.yaml"):
        resume.read_saved_analysis(tmp_path / "missing")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["roi"].update(bbox_yx=[5, 45, 10, 40]), "outside the image"),
        (lambda r: r["roi"].update(bbox_yx=None), "image size and the ROI"),
        (lambda r: r["roi"].update(bbox_yx=[5, 24, 10, 40]), "but the ROI is"),
        (lambda r: r.pop("input"), "not a SAM Particle Counter record"),
    ],
)
def test_broken_records_are_refused(exported, change, message):
    folder = exported[0]
    edit_record(folder, change)
    with pytest.raises(ValueError, match=message):
        resume.read_saved_analysis(folder)


def test_missing_label_file_is_refused(exported):
    folder = exported[0]
    (folder / "final_labels.npy").unlink()
    with pytest.raises(ValueError, match="final_labels.npy is missing"):
        resume.read_saved_analysis(folder)
