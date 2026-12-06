"""The machine-learning dataset built from reviewed exports."""

import json

import numpy as np
import pytest
import tifffile

from sam_particle_counter import dataset

from test_export import export_sample  # noqa: E402  (tests/ is on sys.path)


@pytest.fixture
def sample():
    rng = np.random.default_rng(3)
    source = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    labels = np.zeros((20, 30), dtype=np.int32)
    labels[2:6, 2:6] = 1  # 4 x 4 square
    labels[10, 10] = 2  # a single pixel
    labels[12:14, 20:22] = 5  # two pieces of one particle
    labels[16:18, 26:28] = 5
    return {"source": source, "bbox": [5, 25, 10, 40], "sam2": labels, "final": labels.copy()}


def load_coco(folder):
    return json.loads((folder / "annotations.json").read_text(encoding="utf-8"))


def test_polygons_follow_the_outline():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 2:4] = True
    (polygon,) = dataset.label_polygons(mask, x0=10, y0=20)
    xs, ys = polygon[0::2], polygon[1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (12, 13, 21, 24)


def test_tiny_particles_get_their_box_and_pieces_get_one_polygon_each(sample):
    annotations = {
        a["label_id"]: a for a in dataset.label_annotations(sample["final"], image_id=7, first_id=3)
    }
    assert [a["id"] for a in annotations.values()] == [3, 4, 5]
    assert {a["image_id"] for a in annotations.values()} == {7}
    square = annotations[1]
    assert (square["area"], square["bbox"], square["iscrowd"]) == (16, [2, 2, 4, 4], 0)
    assert annotations[2]["segmentation"] == [[10.0, 10.0, 11.0, 10.0, 11.0, 11.0, 10.0, 11.0]]
    assert annotations[2]["bbox"] == [10, 10, 1, 1]
    assert len(annotations[5]["segmentation"]) == 2
    assert annotations[5]["bbox"] == [20, 12, 8, 6]


def test_only_reviewed_exports_are_used(tmp_path, sample):
    export_sample(tmp_path, sample, image_name="checked", reviewed=True)
    export_sample(tmp_path, sample, image_name="draft")
    result = dataset.build_dataset(tmp_path)

    folder = tmp_path / "ml_dataset"
    assert (result.folder, result.image_count, result.particle_count) == (folder, 1, 3)
    assert result.skipped == [] and result.warnings == []
    coco = load_coco(folder)
    assert coco["categories"] == [{"id": 1, "name": "particle", "supercategory": "particle"}]
    (image,) = coco["images"]
    assert (image["file_name"], image["height"], image["width"]) == ("checked.png", 20, 30)
    assert image["export_folder"] == "checked" and image["roi_bbox_yx"] == [5, 25, 10, 40]
    assert [a["label_id"] for a in coco["annotations"]] == [1, 2, 5]
    assert sorted(p.name for p in (folder / "images").iterdir()) == ["checked.png"]
    assert np.array_equal(tifffile.imread(folder / "masks" / "checked.tif"), sample["final"])
    assert (folder / "images" / "checked.png").read_bytes() == (
        tmp_path / "checked" / "cropped_image.png"
    ).read_bytes()


def test_building_again_replaces_only_what_it_wrote(tmp_path, sample):
    export_sample(tmp_path, sample, image_name="a", reviewed=True)
    export_sample(tmp_path, sample, image_name="b", reviewed=True)
    dataset.build_dataset(tmp_path)
    note = tmp_path / "ml_dataset" / "training_notes.txt"
    note.write_text("mine", encoding="utf-8")

    export_sample(tmp_path, sample, image_name="b")  # no longer reviewed
    dataset.build_dataset(tmp_path)
    folder = tmp_path / "ml_dataset"
    assert [i["file_name"] for i in load_coco(folder)["images"]] == ["a.png"]
    assert sorted(p.name for p in (folder / "masks").iterdir()) == ["a.tif"]
    assert note.read_text(encoding="utf-8") == "mine"


def test_nothing_reviewed_leaves_an_existing_dataset_alone(tmp_path, sample):
    export_sample(tmp_path, sample, image_name="a", reviewed=True)
    dataset.build_dataset(tmp_path)
    export_sample(tmp_path, sample, image_name="a")
    with pytest.raises(ValueError, match="No usable reviewed exports"):
        dataset.build_dataset(tmp_path)
    assert [i["file_name"] for i in load_coco(tmp_path / "ml_dataset")["images"]] == ["a.png"]
    with pytest.raises(ValueError, match="does not exist"):
        dataset.build_dataset(tmp_path / "missing")


def test_problems_are_reported(tmp_path, sample):
    export_sample(tmp_path, sample, image_name="broken", reviewed=True)
    (tmp_path / "broken" / "final_labels.tif").unlink()
    background = dict(sample, final=np.where(sample["final"] == 0, 9, sample["final"]))
    export_sample(tmp_path, background, image_name="paper", reviewed=True)

    result = dataset.build_dataset(tmp_path)
    assert result.image_count == 1
    assert result.skipped == ["broken: final_labels.tif missing"]
    assert len(result.warnings) == 1 and "paper: one particle covers 9" in result.warnings[0]
