"""The machine-learning dataset built from reviewed exports."""

import json

import cv2
import numpy as np
import pytest
import tifffile
import yaml

from sam_particle_counter import dataset

from test_export import export_sample, write_image  # noqa: E402  (tests/ is on sys.path)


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


def fill_polygons(polygons, shape):
    """Fill COCO polygons the way COCO tools do: a pixel is in if its centre is."""
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    filled = np.zeros(shape, dtype=bool)
    for polygon in polygons:  # several polygons of one particle are joined
        px, py = np.array(polygon[0::2]), np.array(polygon[1::2])
        inside = np.zeros(shape, dtype=bool)
        for x1, y1, x2, y2 in zip(px, py, np.roll(px, -1), np.roll(py, -1)):
            if y1 != y2:
                crosses = (y1 > ys) != (y2 > ys)
                inside ^= crosses & (xs < x1 + (ys - y1) * (x2 - x1) / (y2 - y1))
        filled |= inside
    return filled


def without_holes(mask):
    filled = np.zeros(mask.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled.astype(bool)


def test_polygons_run_along_the_pixel_edges():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 2:4] = True
    assert dataset.label_polygons(mask, x0=10, y0=20) == [
        [12.0, 21.0, 14.0, 21.0, 14.0, 25.0, 12.0, 25.0]
    ]
    two_by_two = np.ones((2, 2), dtype=bool)
    assert dataset.label_polygons(two_by_two) == [[0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0]]


def test_pixels_touching_at_a_corner_are_one_piece_and_holes_are_filled():
    diagonal = np.eye(3, dtype=bool)
    (polygon,) = dataset.label_polygons(diagonal)
    assert fill_polygons([polygon], diagonal.shape).tolist() == diagonal.tolist()

    ring = np.ones((5, 5), dtype=bool)
    ring[2, 2] = False
    assert dataset.label_polygons(ring) == [[0.0, 0.0, 5.0, 0.0, 5.0, 5.0, 0.0, 5.0]]


@pytest.mark.parametrize("seed", range(20))
def test_filling_the_polygons_gives_back_the_pixels(seed):
    rng = np.random.default_rng(seed)
    # Blobs of all sizes, with thin parts, diagonal steps, holes and pieces.
    noise = cv2.GaussianBlur(rng.random((40, 50)), (0, 0), sigmaX=float(rng.uniform(0.6, 3)))
    mask = noise > np.quantile(noise, rng.uniform(0.4, 0.8))
    polygons = dataset.label_polygons(mask)
    assert np.array_equal(fill_polygons(polygons, mask.shape), without_holes(mask))
    pieces, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert len(polygons) == len(pieces)


def test_tiny_particles_get_their_square_and_pieces_get_one_polygon_each(sample):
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
    for annotation in annotations.values():
        filled = fill_polygons(annotation["segmentation"], sample["final"].shape)
        assert np.array_equal(filled, sample["final"] == annotation["label_id"])
        assert filled.sum() == annotation["area"]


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

    # Extra training data a user added next to the generated files.
    (tmp_path / "ml_dataset" / "images" / "extra.png").write_bytes(b"image")
    (tmp_path / "ml_dataset" / "masks" / "extra.tif").write_bytes(b"mask")

    export_sample(tmp_path, sample, image_name="b")  # no longer reviewed
    dataset.build_dataset(tmp_path)
    folder = tmp_path / "ml_dataset"
    assert [i["file_name"] for i in load_coco(folder)["images"]] == ["a.png"]
    assert sorted(p.name for p in (folder / "images").iterdir()) == ["a.png", "extra.png"]
    assert sorted(p.name for p in (folder / "masks").iterdir()) == ["a.tif", "extra.tif"]
    assert note.read_text(encoding="utf-8") == "mine"


def test_a_tampered_annotations_file_never_removes_files_outside(tmp_path, sample):
    export_sample(tmp_path, sample, image_name="a", reviewed=True)
    dataset.build_dataset(tmp_path)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep")
    coco_path = tmp_path / "ml_dataset" / "annotations.json"
    coco = load_coco(tmp_path / "ml_dataset")
    coco["images"].append({"file_name": "../../outside.png"})
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    dataset.build_dataset(tmp_path)
    assert outside.read_bytes() == b"keep"
    # An unreadable file only means nothing old is removed.
    coco_path.write_text("not json", encoding="utf-8")
    assert dataset.build_dataset(tmp_path).image_count == 1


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


def set_exported_at(folder, when):
    path = folder / "metadata.yaml"
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    record["exported_at"] = when
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize("later", ["sam2", "sam3"])
def test_an_image_with_two_reviewed_exports_is_used_once(tmp_path, sample, later):
    source = write_image(tmp_path / "images" / "seeds.png", sample["source"])
    out = tmp_path / "out"
    folders = {
        backend: export_sample(
            out, sample, source_path=source, image_name="seeds", reviewed=True, backend=backend
        ).folder
        for backend in ("sam2", "sam3")
    }
    assert sorted(f.name for f in folders.values()) == ["seeds", "seeds_sam3"]
    earlier = "sam3" if later == "sam2" else "sam2"
    set_exported_at(folders[earlier], "2026-12-18T10:00:00+09:00")
    set_exported_at(folders[later], "2026-12-18T11:00:00+09:00")
    # Another image is not affected.
    export_sample(out, sample, image_name="other", reviewed=True)

    result = dataset.build_dataset(out)
    assert result.image_count == 2
    names = [i["export_folder"] for i in load_coco(out / "ml_dataset")["images"]]
    assert names == sorted(["other", folders[later].name], key=str.casefold)
    assert result.skipped == [
        f"{folders[earlier].name}: {folders[later].name} is a later reviewed export "
        "of the same image"
    ]
