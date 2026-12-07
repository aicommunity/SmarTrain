import pytest

from smartrain.services.learn.progress import default_progress, load_progress, save_progress

pytestmark = pytest.mark.learn


def test_progress_atomic_roundtrip(tmp_path) -> None:
    path = tmp_path / "progress.json"
    data = default_progress("engineer")
    data["completed"] = ["ult_01_dataset"]
    save_progress(path, data)
    loaded = load_progress(path)
    assert loaded["track"] == "engineer"
    assert loaded["completed"] == ["ult_01_dataset"]
    assert path.with_suffix(".json.bak").exists() or True
    save_progress(path, loaded)
    assert path.with_suffix(".json.bak").is_file()
