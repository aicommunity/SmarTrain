from __future__ import annotations

from smartrain.core.runtime.dataset_hash import calculate_dataset_hash as runtime_dataset_hash
from smartrain.services.datasets.dataset_hash import calculate_dataset_hash as scan_dataset_hash


def test_runtime_and_scan_hashes_ignore_scan_generated_passport(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    images = dataset / "train" / "images"
    images.mkdir(parents=True)
    (images / "frame.jpg").write_bytes(b"image bytes")
    (dataset / "train" / "labels").mkdir()
    (dataset / "train" / "labels" / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    before_runtime = runtime_dataset_hash(str(dataset))
    before_scan = scan_dataset_hash(str(dataset))
    assert before_runtime == before_scan

    passport = dataset / "dataset_passport.json"
    passport.write_text('{"generated_at":"first scan"}\n', encoding="utf-8")
    after_first_scan_runtime = runtime_dataset_hash(str(dataset))
    after_first_scan = scan_dataset_hash(str(dataset))
    assert after_first_scan_runtime == before_runtime
    assert after_first_scan == before_scan

    passport.write_text('{"generated_at":"repeat scan","note":"metadata changed"}\n', encoding="utf-8")
    assert runtime_dataset_hash(str(dataset)) == before_runtime
    assert scan_dataset_hash(str(dataset)) == before_scan


def test_runtime_and_scan_hashes_ignore_ultralytics_label_cache(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    labels = dataset / "train" / "labels"
    labels.mkdir(parents=True)
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    before_runtime = runtime_dataset_hash(str(dataset))
    before_scan = scan_dataset_hash(str(dataset))
    assert before_runtime == before_scan

    (labels / "labels.cache").write_bytes(b"Ultralytics generated cache")
    assert runtime_dataset_hash(str(dataset)) == before_runtime
    assert scan_dataset_hash(str(dataset)) == before_scan
