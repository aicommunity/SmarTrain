from smartrain.core.training.course_reference_model import reference_model_path
from smartrain.services.learn.model_validation import verify


def test_packaged_checkpoint_loads_and_executes_in_independent_worker(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    context = {}
    ok, detail = verify("checkpoint", project, {"weights": str(reference_model_path())}, context)
    assert ok, detail
    evidence = context["independent_validations"][0]
    assert evidence["class_count"] == 2
    assert evidence["task"] == "detect"
    assert evidence["validator_version"] == 1
    assert not list(project.iterdir()), "worker evidence must remain outside learner inputs"


def test_predict_worker_checks_coordinates_without_source_variable_names(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    import pytest
    import torch

    from smartrain.services.learn.model_validation import _predict

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fixture")
    result = SimpleNamespace(path="frame.jpg", boxes=SimpleNamespace(
        cls=torch.tensor([1]), data=torch.tensor([[10., 20., 30., 40., .9, 1.]])))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: SimpleNamespace(
        predict=lambda **kwargs: [result])))
    monkeypatch.setattr("smartrain.core.training.course_reference_model.reference_model_path", lambda: weights)
    row = {"name": "frame.jpg", "class_counts": {"1": 1}, "boxes": [
        {"class_id": 1, "confidence": .9, "xyxy": [10., 20., 30., 40.]}]}
    payload = {label: {"conf": .25, "frames": [row.copy()]} for label in ("baseline", "selected", "reference")}
    report = tmp_path / "report.json"
    report.write_text(json.dumps(payload))
    parameters = {"weights": str(weights), "report": str(report), "images": str(tmp_path), "device": "cpu"}
    assert _predict(parameters)["groups_checked"] == 3
    payload["selected"]["frames"][0]["boxes"][0]["xyxy"][0] = 99
    report.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="координаты"):
        _predict(parameters)
