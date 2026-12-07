import pytest

from smartrain.services.learn.demo_dataset import seed_demo_into_workspace, write_yolo_split_dataset

pytestmark = pytest.mark.learn


def test_write_yolo_split_dataset(tmp_path) -> None:
    ds = write_yolo_split_dataset(tmp_path, name="demo")
    assert (ds / "data.yaml").is_file()
    assert (ds / "train" / "images" / "train_0.jpg").is_file()


def test_seed_demo_into_workspace(tmp_path) -> None:
    path = seed_demo_into_workspace(tmp_path, force=True)
    assert path.is_dir()
    assert (path / "data.yaml").is_file()
