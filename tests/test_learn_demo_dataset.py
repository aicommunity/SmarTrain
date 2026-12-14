import hashlib
import json
from pathlib import Path

import pytest

from smartrain.services.learn.demo_dataset import (
    DEFAULT_SEED,
    GENERATOR_VERSION,
    MIN_VISIBLE_FRACTION,
    render_scene,
    seed_demo_into_workspace,
    write_yolo_split_dataset,
)

pytestmark = pytest.mark.learn


def test_write_yolo_split_dataset(tmp_path) -> None:
    ds = write_yolo_split_dataset(tmp_path, name="demo")
    assert (ds / "data.yaml").is_file()
    assert (ds / "train" / "images" / "train_0.jpg").is_file()


def test_seed_demo_into_workspace(tmp_path) -> None:
    path = seed_demo_into_workspace(tmp_path, force=True)
    assert path.is_dir()
    assert (path / "data.yaml").is_file()


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_profiles_are_deterministic_nested_and_cross_split_unique(tmp_path) -> None:
    short = write_yolo_split_dataset(tmp_path / "short", profile="cpu", seed=DEFAULT_SEED)
    extended = write_yolo_split_dataset(tmp_path / "extended", profile="cuda", seed=DEFAULT_SEED)
    short_manifest = json.loads((short / "dataset_manifest.json").read_text(encoding="utf-8"))
    extended_manifest = json.loads((extended / "dataset_manifest.json").read_text(encoding="utf-8"))

    assert short_manifest["generator_version"] == extended_manifest["generator_version"] == GENERATOR_VERSION == 3
    assert short_manifest["split_counts"] == {"train": 12, "val": 12, "test": 12}
    assert extended_manifest["split_counts"] == {"train": 240, "val": 12, "test": 12}
    assert short_manifest["splits"]["train"] == extended_manifest["splits"]["train"][:12]
    for split in ("train", "val", "test"):
        short_files = sorted((short / split / "images").glob("*.jpg"))
        long_files = sorted((extended / split / "images").glob("*.jpg"))
        if split == "train":
            assert len(long_files) == 240
            long_by_name = {path.name: _sha(path) for path in long_files}
            assert {path.name: _sha(path) for path in short_files} == {
                path.name: long_by_name[path.name] for path in short_files
            }
        else:
            assert [_sha(path) for path in short_files] == [_sha(path) for path in long_files]
        assert short_manifest["class_counts"][split]["helmet"] > 0
        assert short_manifest["class_counts"][split]["vest"] > 0

    for root, manifest in ((short, short_manifest), (extended, extended_manifest)):
        split_hashes = []
        for split in ("train", "val", "test"):
            current = {_sha(path) for path in (root / split / "images").glob("*.jpg")}
            assert not any(current.intersection(previous) for previous in split_hashes)
            split_hashes.append(current)
        for record in manifest["files"]:
            assert _sha(root / record["image"]) == record["image_sha256"]
            assert _sha(root / record["label"]) == record["label_sha256"]

    image_a, labels_a = render_scene(7, seed=123, split="train")
    image_b, labels_b = render_scene(7, seed=123, split="train")
    assert image_a.tobytes() == image_b.tobytes()
    assert labels_a == labels_b
    image_c, _ = render_scene(7, seed=123, split="val")
    assert image_a.tobytes() != image_c.tobytes()


def test_single_class_dataset_remaps_selected_class_to_zero(tmp_path) -> None:
    ds = write_yolo_split_dataset(tmp_path, name="vest_only", class_names=["vest"], per_split=4)
    manifest = json.loads((ds / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["class_names"] == ["vest"]
    assert manifest["class_counts"]["train"]["vest"] > 0
    for label in (ds / "train" / "labels").glob("*.txt"):
        assert all(not line or line.startswith("0 ") for line in label.read_text(encoding="utf-8").splitlines())


def test_v3_scenes_are_crowded_with_small_and_overlapping_objects() -> None:
    frames = [render_scene(index, split="train")[1] for index in range(120)]
    boxes = [box for frame in frames for _, box in frame]
    assert sum(len(frame) >= 4 for frame in frames) >= 30
    assert sum((box[2] - box[0]) < 10 for box in boxes) >= 5  # far, small objects
    assert any(box[0] <= 0 or box[2] >= 128 for box in boxes)  # cut by the frame edge
    overlapping = 0
    for frame in frames:
        vests = [box for class_id, box in frame if class_id == 1]
        overlapping += any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                           for i, a in enumerate(vests) for b in vests[i + 1:])
    assert overlapping >= 5
    assert 0 < MIN_VISIBLE_FRACTION < 1


def test_split_counts_override_profiles_for_the_reference_test_set(tmp_path) -> None:
    ds = write_yolo_split_dataset(tmp_path, name="ref", profile="reference",
                                  split_counts={"train": 2, "val": 1, "test": 3})
    manifest = json.loads((ds / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["profile"] == "reference"
    assert manifest["split_counts"] == {"train": 2, "val": 1, "test": 3}
    with pytest.raises(ValueError):
        write_yolo_split_dataset(tmp_path, name="bad", split_counts={"train": 1, "val": 0, "test": 1})


def test_ult01_transfer_frame_has_exactly_the_vest_the_check_expects() -> None:
    import tomllib

    from smartrain.services.learn.workspace import ULT01_TRANSFER_CLASS_ID, ULT01_TRANSFER_FRAME

    checks = tomllib.loads(
        (Path(__file__).parents[1] / "smartrain" / "courses" / "checks.toml").read_text(encoding="utf-8"))
    check = next(item for item in checks["checks"] if item["id"] == "ult_01_dataset_transfer")
    condition = check["conditions"][0]
    assert condition["path"] == f"dataset/{ULT01_TRANSFER_FRAME}"
    index = int(Path(ULT01_TRANSFER_FRAME).stem.split("_")[-1])
    _, boxes = render_scene(index, split="test")
    vests = [box for class_id, box in boxes if class_id == ULT01_TRANSFER_CLASS_ID]
    assert len(vests) == 1
    assert [round(value) for value in vests[0]] == condition["box_px"]


def test_existing_cpu_data_is_not_silently_reused_for_cuda(tmp_path):
    import pytest

    from smartrain.services.learn.demo_dataset import DatasetProfileMismatch, seed_demo_into_project

    dataset = seed_demo_into_project(tmp_path, profile="cpu")
    before = (dataset / "dataset_manifest.json").read_bytes()
    with pytest.raises(DatasetProfileMismatch, match="dataset_profile_mismatch"):
        seed_demo_into_project(tmp_path, profile="cuda")
    assert (dataset / "dataset_manifest.json").read_bytes() == before
