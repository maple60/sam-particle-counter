import csv
import json
import math

import cv2
import numpy as np
import pytest
import tifffile

from sam_particle_counter import export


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


def test_export_dir_name_is_sanitized(tmp_path):
    folder = export.ensure_export_dir(tmp_path, "plot 3/a")
    assert folder.is_dir()
    assert folder.parent == tmp_path
    assert folder.name.startswith("plot_3_a_")


def test_metadata_counts():
    sam2 = np.zeros((5, 5), dtype=np.int32)
    sam2[0, 0], sam2[1, 1], sam2[2, 2] = 1, 2, 3
    final = sam2.copy()
    final[final == 2] = 0
    metadata = export.build_export_metadata(
        image_name="img",
        source_shape_hw=(50, 60),
        cropped_layer_name="img_cropped",
        cropped_shape_hw=(5, 5),
        sam2_layer_name="sam2",
        final_layer_name="final",
        sam2_params={"points_per_side": 56},
        dedup_removed_count=4,
        sam2_labels=sam2,
        final_labels=final,
        roi_bbox_yx=[1, 6, 2, 7],
        output_files=["a.png"],
        sam2_checkpoint_and_cfg=("ckpt.pt", "cfg.yaml"),
    )
    assert metadata["counts"] == {
        "sam2_raw_count_before_dedup": 7,
        "sam2_after_dedup_count": 3,
        "dedup_removed_count": 4,
        "final_count": 2,
        "manual_delta_count_net": -1,
        "manual_added_estimated": 0,
        "manual_removed_estimated": 1,
    }
    assert metadata["sam2_model"]["checkpoint_and_cfg"] == ["ckpt.pt", "cfg.yaml"]
    assert list(metadata) == [
        "run_timestamp_utc",
        "input_image_layer",
        "source_image_shape_hw",
        "cropped_layer_name",
        "cropped_shape_hw",
        "roi_bbox_yx",
        "sam2_model",
        "counts",
        "layers_used",
        "randomness",
        "runtime_environment",
        "output_files",
    ]
    json.dumps(metadata)  # must be serializable as is


EXPORT_FILES = [
    "cropped_image.png",
    "final_blobs.csv",
    "final_labels.npy",
    "final_labels.tif",
    "final_overlay.png",
    "run_metadata.json",
    "sam2_blobs.csv",
    "sam2_labels.npy",
    "sam2_labels.tif",
    "sam2_only_overlay.png",
    "source_with_roi.png",
]


def test_write_export_creates_every_file(tmp_path):
    rng = np.random.default_rng(1)
    source = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    bbox = [5, 25, 10, 40]
    cropped = source[5:25, 10:40]
    sam2 = np.zeros(cropped.shape[:2], dtype=np.int32)
    sam2[2:6, 2:6], sam2[10:14, 10:14], sam2[15:18, 20:28] = 1, 2, 3
    final = sam2.copy()
    final[final == 2] = 0

    metadata = export.write_export(
        tmp_path,
        image_name="sample",
        source_rgb=source,
        cropped_rgb=cropped,
        cropped_layer_name="sample_cropped",
        sam2_labels=sam2,
        final_labels=final,
        sam2_layer_name="sample_cropped_sam2_auto_labels_original",
        final_layer_name="sample_cropped_sam2_auto_labels",
        roi_bbox_yx=bbox,
        sam2_params={"points_per_side": 56},
        dedup_removed_count=1,
        sam2_checkpoint_and_cfg=("ckpt.pt", "cfg.yaml"),
    )

    assert sorted(p.name for p in tmp_path.iterdir()) == EXPORT_FILES
    assert metadata["output_files"] == EXPORT_FILES
    saved = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
    assert saved["counts"]["final_count"] == 2
    assert saved["roi_bbox_yx"] == bbox
    assert saved["source_image_shape_hw"] == [40, 50]
    assert saved["cropped_shape_hw"] == [20, 30]

    png = cv2.cvtColor(cv2.imread(str(tmp_path / "cropped_image.png")), cv2.COLOR_BGR2RGB)
    assert np.array_equal(png, cropped)
    assert np.array_equal(np.load(tmp_path / "sam2_labels.npy"), sam2)
    with (tmp_path / "final_blobs.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["id"] for row in rows] == ["1", "3"]
    assert float(rows[0]["centroid_global_x"]) == pytest.approx(3.5 + 10)
