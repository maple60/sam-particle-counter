import csv
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import yaml

from sam_particle_counter import __version__, export, provenance


def blobs_by_id(labels, roi_bbox_yx=None):
    return {row["id"]: row for row in export.compute_blob_metrics(labels, roi_bbox_yx)}


class TestBlobMetrics:
    def test_rectangle(self):
        labels = np.zeros((10, 12), dtype=np.int32)
        labels[2:6, 3:9] = 3  # 4 rows x 6 columns
        row = blobs_by_id(labels)[3]

        assert row["area_px"] == 24
        assert (row["bbox_x_min"], row["bbox_x_max"]) == (3, 8)
        assert (row["bbox_y_min"], row["bbox_y_max"]) == (2, 5)
        assert (row["bbox_width"], row["bbox_height"]) == (6, 4)
        assert (row["centroid_x"], row["centroid_y"]) == (5.5, 3.5)
        # The contour runs through pixel centres: 2 * (5 + 3).
        assert row["perimeter_px"] == pytest.approx(16.0)
        assert row["circularity"] == pytest.approx(4 * math.pi * 24 / 16**2)
        # Variance of n equally spaced pixels is (n^2 - 1) / 12.
        assert row["major_axis_length_px"] == pytest.approx(4 * math.sqrt(35 / 12))
        assert row["minor_axis_length_px"] == pytest.approx(4 * math.sqrt(15 / 12))
        assert row["orientation_deg"] == pytest.approx(0.0)
        assert row["convex_area_px"] == 24
        assert row["solidity"] == 1.0
        assert row["extent"] == 1.0
        assert row["equivalent_diameter_px"] == pytest.approx(math.sqrt(4 * 24 / math.pi))
        assert row["touches_border"] is False

    def test_tall_rectangle_is_oriented_at_90_degrees(self):
        labels = np.zeros((12, 6), dtype=np.int32)
        labels[1:11, 2:4] = 1
        assert blobs_by_id(labels)[1]["orientation_deg"] == pytest.approx(90.0)

    def test_l_shape_is_not_solid(self):
        labels = np.zeros((10, 10), dtype=np.int32)
        labels[1:8, 1:3] = 1
        labels[6:8, 1:8] = 1
        row = blobs_by_id(labels)[1]
        assert row["convex_area_px"] > row["area_px"]
        assert row["solidity"] < 1.0
        assert row["extent"] < 1.0

    def test_single_pixel(self):
        labels = np.zeros((5, 5), dtype=np.int32)
        labels[2, 2] = 7
        row = blobs_by_id(labels)[7]
        assert row["area_px"] == 1
        assert row["perimeter_px"] == 0.0
        assert math.isnan(row["circularity"])
        assert math.isnan(row["major_axis_length_px"])
        assert math.isnan(row["aspect_ratio"])
        assert row["convex_area_px"] == 1

    def test_border_contact(self):
        labels = np.zeros((10, 10), dtype=np.int32)
        labels[0:2, 4:6] = 1  # top edge
        labels[4:6, 8:10] = 2  # right edge
        labels[4:6, 4:6] = 3  # inside
        rows = blobs_by_id(labels)
        assert rows[1]["touches_border"] and rows[2]["touches_border"]
        assert not rows[3]["touches_border"]

    def test_global_coordinates_add_the_crop_offset(self):
        labels = np.zeros((10, 10), dtype=np.int32)
        labels[2:4, 5:7] = 1
        row = blobs_by_id(labels, roi_bbox_yx=[100, 110, 200, 210])[1]
        assert row["centroid_global_x"] == row["centroid_x"] + 200
        assert row["centroid_global_y"] == row["centroid_y"] + 100
        assert row["bbox_global_x_min"] == 205
        assert row["bbox_global_y_min"] == 102

    def test_ids_are_sorted_and_may_have_gaps(self):
        labels = np.zeros((10, 10), dtype=np.int32)
        labels[0, 0] = 40
        labels[5, 5] = 2
        assert [row["id"] for row in export.compute_blob_metrics(labels)] == [2, 40]

    def test_empty_image_has_no_rows(self):
        assert export.compute_blob_metrics(np.zeros((5, 5), dtype=np.int32)) == []


def random_labels(rng, h, w, n):
    """Overlapping shapes with sparse IDs, some split in two or crossing the edge."""
    labels = np.zeros((h, w), dtype=np.int32)
    for label_id in rng.choice(np.arange(1, n * 3), size=n, replace=False):
        label_id = int(label_id)
        kind = rng.integers(0, 5)
        cx, cy = int(rng.integers(-5, w + 5)), int(rng.integers(-5, h + 5))
        if kind == 0:
            axes = (int(rng.integers(1, 40)), int(rng.integers(1, 40)))
            cv2.ellipse(labels, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, label_id, -1)
        elif kind == 1:
            end = (cx + int(rng.integers(-30, 30)), cy + int(rng.integers(-30, 30)))
            cv2.line(labels, (cx, cy), end, label_id, 1)
        elif kind == 2:
            labels[min(max(cy, 0), h - 1), min(max(cx, 0), w - 1)] = label_id
        elif kind == 3:
            cv2.circle(labels, (cx, cy), int(rng.integers(2, 15)), label_id, -1)
            cv2.circle(labels, (cx + 60, cy + 40), int(rng.integers(2, 15)), label_id, -1)
        else:
            cv2.circle(labels, (cx, cy), int(rng.integers(8, 30)), label_id, 4)
    return labels


def reference_metrics(labels):
    """Straightforward whole-image computation, to check the faster bbox-local one."""
    rows = {}
    for label_id in np.unique(labels):
        if label_id <= 0:
            continue
        mask = (labels == label_id).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        convex_area = int(mask.sum())
        if len(xs) >= 3:
            hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
            if len(hull) >= 3:
                hull_mask = np.zeros_like(mask)
                cv2.fillConvexPoly(hull_mask, hull, 1)
                convex_area = max(int(hull_mask.sum()), convex_area)
        rows[int(label_id)] = {
            "area_px": int(mask.sum()),
            "bbox_x_min": int(xs.min()),
            "bbox_y_max": int(ys.max()),
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
            "perimeter_px": float(perimeter),
            "convex_area_px": convex_area,
        }
    return rows


def test_metrics_match_whole_image_reference():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(15):
        h, w = int(rng.integers(20, 200)), int(rng.integers(20, 200))
        labels = random_labels(rng, h, w, int(rng.integers(1, 40)))
        expected = reference_metrics(labels)
        actual = blobs_by_id(labels)
        assert actual.keys() == expected.keys()
        for label_id, want in expected.items():
            got = actual[label_id]
            for key, value in want.items():
                assert got[key] == pytest.approx(value), (label_id, key)
            checked += 1
    assert checked > 100


def test_blob_csv_has_one_row_per_label(tmp_path):
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[0:2, 0:2] = 1
    labels[5:8, 5:8] = 4
    path = tmp_path / "blobs.csv"
    export.write_blob_csv(path, labels)

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == export.BLOB_CSV_COLUMNS
    assert [row["id"] for row in rows] == ["1", "4"]
    assert [row["touches_border"] for row in rows] == ["True", "False"]


def test_label_files_round_trip_int32(tmp_path):
    labels = np.zeros((30, 40), dtype=np.int32)
    labels[3:9, 4:12] = 5
    labels[20, 30] = 70000  # above the uint16 range
    stem = tmp_path / "final_labels"
    export.write_label_artifacts(stem, labels)

    for loaded in (
        np.load(stem.with_suffix(".npy")),
        tifffile.imread(stem.with_suffix(".tif")),
        cv2.imread(str(stem.with_suffix(".tif")), cv2.IMREAD_UNCHANGED),
    ):
        assert loaded.dtype == np.int32
        assert np.array_equal(loaded, labels)


def test_count_positive_labels():
    labels = np.array([[0, 3, 3], [9, 0, -1]])
    assert export.count_positive_labels(labels) == 2


def test_label_colors_cycle_and_background_is_black():
    palette_size = len(export.label_palette())
    assert export.label_color(0) == (0, 0, 0)
    assert export.label_color(1) == export.label_color(1 + palette_size)
    assert export.label_color(1) != export.label_color(2)


def test_overlay_tints_labels_and_keeps_background():
    image = np.full((60, 60, 3), 200, dtype=np.uint8)
    labels = np.zeros((60, 60), dtype=np.int32)
    labels[10:50, 10:50] = 1
    overlay = export.build_overlay_with_ids(image, labels)
    assert overlay.shape == image.shape and overlay.dtype == np.uint8
    assert np.array_equal(overlay[2, 2], image[2, 2])
    assert not np.array_equal(overlay[12, 12], image[12, 12])


def test_roi_overlay_draws_only_when_a_box_is_given():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    assert np.array_equal(export.build_roi_overlay(image, None), image)
    drawn = export.build_roi_overlay(image, [10, 40, 10, 40])
    assert drawn[10, 25].tolist() == [255, 140, 0]


def test_folder_names_are_sanitized():
    assert export.safe_name("plot 3/a") == "plot_3_a"
    assert export.safe_name("..") == "image"


def test_metadata_counts_and_record():
    sam2 = np.zeros((5, 5), dtype=np.int32)
    sam2[0, 0], sam2[1, 1], sam2[2, 2] = 1, 2, 3
    final = sam2.copy()
    final[final == 2] = 0
    metadata = export.build_metadata(
        image_name="img",
        source_path=Path("data/img.png"),
        source_sha256="ab" * 32,
        source_shape_hw=(50, 60),
        cropped_layer_name="img_cropped",
        cropped_shape_hw=(5, 5),
        roi_bbox_yx=[1, 6, 2, 7],
        model_info={"model": "m", "checkpoint": "c.pt", "config": "cfg.yaml"},
        run={
            "sam2_params": {"points_per_side": 56},
            "dedup_removed_count": 4,
            "large_removed_count": 1,
            "device": "cuda",
            "run_at": "2026-12-06T20:00:00+09:00",
        },
        auto_labels=sam2,
        final_labels=final,
        auto_layer_name="sam2",
        final_layer_name="final",
        exported_at=datetime(2026, 12, 6, 11, 5, tzinfo=timezone.utc),
    )
    assert metadata["counts"] == {
        "sam2_raw_count_before_dedup": 7,
        "sam2_after_dedup_count": 3,
        "dedup_removed_count": 4,
        "large_removed_count": 1,
        "size_filter_removed_count": 0,
        "final_count": 2,
        "manual_delta_count_net": -1,
        "manual_added_estimated": 0,
        "manual_removed_estimated": 1,
    }
    assert metadata["exported_at"] == "2026-12-06T11:05:00+00:00"
    assert metadata["input"] == {
        "image_name": "img",
        "path": str(Path("data/img.png")),
        "sha256": "ab" * 32,
        "height_px": 50,
        "width_px": 60,
    }
    assert metadata["roi"]["bbox_yx"] == [1, 6, 2, 7]
    assert metadata["sam2"] == {
        "model": "m",
        "checkpoint": "c.pt",
        "config": "cfg.yaml",
        "device": "cuda",
        "run_at": "2026-12-06T20:00:00+09:00",
        "auto_params": {"points_per_side": 56},
    }
    assert metadata["hand_edits"] == {"changed_pixels": 1, "changed_fraction": 0.04}
    assert metadata["software"]["sam-particle-counter"] == __version__
    assert metadata["reviewed"] is False
    assert list(metadata) == [
        "metadata_version",
        "exported_at",
        "reviewed",
        "input",
        "roi",
        "cropped",
        "sam2",
        "counts",
        "size_filters",
        "hand_edits",
        "layers_used",
        "files",
        "software",
    ]
    assert yaml.safe_load(yaml.safe_dump(metadata)) == metadata


EXPORT_FILES = [
    "cropped_image.png",
    "final_blobs.csv",
    "final_labels.npy",
    "final_labels.tif",
    "final_overlay.png",
    "metadata.yaml",
    "sam2_blobs.csv",
    "sam2_labels.npy",
    "sam2_labels.tif",
    "sam2_only_overlay.png",
    "source_with_roi.png",
]


@pytest.fixture
def sample():
    rng = np.random.default_rng(1)
    source = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    sam2 = np.zeros((20, 30), dtype=np.int32)
    sam2[2:6, 2:6], sam2[10:14, 10:14], sam2[15:18, 20:28] = 1, 2, 3
    final = sam2.copy()
    final[final == 2] = 0
    return {"source": source, "bbox": [5, 25, 10, 40], "sam2": sam2, "final": final}


def export_sample(
    output_dir, sample, source_path=None, image_name="sample", reviewed=False, backend="sam2"
):
    ymin, ymax, xmin, xmax = sample["bbox"]
    if backend == "sam3":
        model_info = {"model": "facebook/sam3", "revision": "r", "checkpoint": "model.safetensors"}
        run = {
            "backend": "sam3",
            "sam3_params": {"prompt": "seeds", "threshold": 0.5, "mask_threshold": 0.5},
            "raw_count": 3,
        }
    else:
        model_info = {"model": "m", "checkpoint": "c.pt", "config": "cfg.yaml"}
        run = {"sam2_params": {"points_per_side": 56}, "dedup_removed_count": 1}
    return export.write_export(
        output_dir,
        image_name=image_name,
        source_path=source_path,
        source_rgb=sample["source"],
        cropped_rgb=sample["source"][ymin:ymax, xmin:xmax],
        cropped_layer_name=f"{image_name}_cropped",
        auto_labels=sample["sam2"],
        final_labels=sample["final"],
        auto_layer_name=f"{image_name}_cropped_{backend}_auto_labels_original",
        final_layer_name=f"{image_name}_cropped_{backend}_auto_labels",
        roi_bbox_yx=sample["bbox"],
        model_info=model_info,
        run=run,
        reviewed=reviewed,
    )


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return path


def summary(output_dir):
    return export.read_summary_rows(output_dir / export.SUMMARY_CSV_NAME)


def test_write_export_creates_every_file(tmp_path, sample):
    result = export_sample(tmp_path, sample)

    folder = tmp_path / "sample"
    assert (result.folder, result.output_name) == (folder, "sample")
    assert sorted(p.name for p in folder.iterdir()) == EXPORT_FILES
    saved = yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))
    assert saved == result.metadata
    assert saved["files"] == EXPORT_FILES
    assert saved["counts"]["final_count"] == 2
    assert saved["roi"]["bbox_yx"] == sample["bbox"]
    assert saved["input"]["path"] is None and saved["input"]["sha256"] is None
    assert (saved["input"]["height_px"], saved["input"]["width_px"]) == (40, 50)
    assert (saved["cropped"]["height_px"], saved["cropped"]["width_px"]) == (20, 30)

    png = cv2.cvtColor(cv2.imread(str(folder / "cropped_image.png")), cv2.COLOR_BGR2RGB)
    assert np.array_equal(png, sample["source"][5:25, 10:40])
    assert np.array_equal(np.load(folder / "sam2_labels.npy"), sample["sam2"])
    with (folder / "final_blobs.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["id"] for row in rows] == ["1", "3"]
    assert float(rows[0]["centroid_global_x"]) == pytest.approx(3.5 + 10)

    columns, rows = summary(tmp_path)
    assert columns == export.SUMMARY_COLUMNS
    assert [(r["output_name"], r["final_count"], r["sam2_count"]) for r in rows] == [
        ("sample", "2", "3")
    ]
    assert rows[0]["sam2_raw_count"] == "4" and rows[0]["points_per_side"] == "56"

    # An image that was not opened from a file is matched by its folder name.
    assert export_sample(tmp_path, sample).folder == folder
    assert len(summary(tmp_path)[1]) == 1


def test_exporting_the_same_image_again_overwrites_its_folder(tmp_path, sample):
    image = write_image(tmp_path / "images" / "sample.png", sample["source"])
    out = tmp_path / "out"
    first = export_sample(out, sample, source_path=image)
    assert first.metadata["input"]["sha256"] == provenance.file_sha256(image)
    assert first.metadata["input"]["path"] == str(image.resolve())

    # Moved and renamed, but the same file: same folder, same row, new counts.
    moved = tmp_path / "moved" / "renamed.png"
    moved.parent.mkdir()
    shutil.copy(image, moved)
    sample["final"] = sample["sam2"]
    second = export_sample(out, sample, source_path=moved, image_name="renamed")

    assert second.folder == first.folder == out / "sample"
    assert sorted(p.name for p in out.iterdir()) == ["particle_counts.csv", "sample"]
    (row,) = summary(out)[1]
    assert row["final_count"] == "3"
    assert row["file_path"] == str(moved.resolve())
    assert row["file_sha256"] == provenance.file_sha256(image)


def test_a_different_image_with_the_same_name_gets_its_own_folder(tmp_path, sample):
    first_image = write_image(tmp_path / "a" / "sample.png", sample["source"])
    second_image = write_image(tmp_path / "b" / "sample.png", 255 - sample["source"])
    out = tmp_path / "out"
    export_sample(out, sample, source_path=first_image)
    second = export_sample(out, sample, source_path=second_image)

    sha = provenance.file_sha256(second_image)
    assert second.folder == out / f"sample_{sha[:8]}"
    assert [row["output_name"] for row in summary(out)[1]] == ["sample", f"sample_{sha[:8]}"]


def test_a_taken_suffixed_name_is_not_overwritten(tmp_path, sample):
    first = write_image(tmp_path / "a" / "sample.png", sample["source"])
    third = write_image(tmp_path / "c" / "sample.png", 255 - sample["source"])
    third_sha = provenance.file_sha256(third)
    # Another image happens to be named like the third one's short suffix.
    second = write_image(tmp_path / "b" / "other.png", sample["source"][::-1].copy())
    out = tmp_path / "out"
    export_sample(out, sample, source_path=first)
    taken = export_sample(out, sample, source_path=second, image_name=f"sample_{third_sha[:8]}")
    result = export_sample(out, sample, source_path=third)

    assert result.folder == out / f"sample_{third_sha}"
    record = yaml.safe_load((taken.folder / "metadata.yaml").read_text(encoding="utf-8"))
    assert record["input"]["sha256"] == provenance.file_sha256(second)
    assert len(summary(out)[1]) == 3

    # The dataset folder name is never used for an image.
    assert export_sample(out, sample, image_name="ML_dataset").folder == out / "ML_dataset_2"

    # Without a file there is no SHA-256: a folder of a file-based image is not reused.
    (out / export.SUMMARY_CSV_NAME).unlink()
    assert export_sample(out, sample).folder == out / "sample_2"


def test_summary_csv_keeps_added_columns_and_is_not_broken_by_a_failed_write(
    tmp_path, sample, monkeypatch
):
    csv_path = tmp_path / export.SUMMARY_CSV_NAME
    export_sample(tmp_path, sample, image_name="other")
    columns, rows = summary(tmp_path)
    rows[0]["note"] = "checked"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[*columns, "note"])
        writer.writeheader()
        writer.writerows(rows)

    export_sample(tmp_path, sample)
    columns, rows = summary(tmp_path)
    assert columns[-1] == "note"
    assert [(r["output_name"], r["note"]) for r in rows] == [("other", "checked"), ("sample", "")]

    # Exporting "other" again keeps its note and its place.
    sample["final"] = sample["sam2"]
    export_sample(tmp_path, sample, image_name="other")
    rows = summary(tmp_path)[1]
    assert [(r["output_name"], r["note"], r["final_count"]) for r in rows] == [
        ("other", "checked", "3"),
        ("sample", "", "2"),
    ]

    before = csv_path.read_bytes()

    def locked(*_args):
        raise PermissionError("in use")

    monkeypatch.setattr(export.os, "replace", locked)
    with pytest.raises(PermissionError, match="Close it"):
        export_sample(tmp_path, sample, image_name="third")
    assert csv_path.read_bytes() == before
    assert not list(tmp_path.glob(".particle_counts-*"))
