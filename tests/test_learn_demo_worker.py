from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from smartrain.services.learn import demo_worker


def test_yolo_info_report_is_structured_and_calls_model_info(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "yolo11n.pt"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(demo_worker, "pinned_model_path", lambda *_args: checkpoint)
    info_calls = []

    class FakeCore:
        task = "detect"
        model = [object(), object(), object()]

        def parameters(self):
            return [SimpleNamespace(numel=lambda: 17), SimpleNamespace(numel=lambda: 23)]

    class FakeYOLO:
        def __init__(self, path):
            assert path == str(checkpoint)
            self.model = FakeCore()
            self.names = {index: name for index, name in enumerate(
                ["person", "bicycle", "car", *[f"class_{index}" for index in range(77)]]
            )}
            self.task = "detect"

        def info(self):
            info_calls.append(True)
            print("YOLO model summary")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))

    result = demo_worker.yolo_info_report(tmp_path)

    assert info_calls == [True]
    assert result["class_count"] == 80
    assert result["class_names_sample"][:3] == ["person", "bicycle", "car"]
    assert result["helmet_in_classes"] is False
    assert result["layers"] == 3
    assert result["parameters"] == 40
    assert result["info_output"] == "YOLO model summary"


def test_worker_rejects_unknown_demo_before_model_loading() -> None:
    with pytest.raises(ValueError, match="Неизвестная демонстрация"):
        demo_worker.worker_argv("arbitrary-command")
