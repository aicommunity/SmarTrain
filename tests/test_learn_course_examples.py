"""Verify the examples in the course against the packaged resources and actual lesson checks."""

import runpy
from pathlib import Path
from xml.etree import ElementTree

import pytest

from smartrain.services.learn.catalog import load_catalog, load_checks, load_glossary
from smartrain.services.learn.lesson_markup import glossary_refs
from smartrain.services.learn.resources import course_asset_bytes, course_resource
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def _labels(name):
    svg = ElementTree.fromstring(course_asset_bytes(f"illustrations/{name}.svg"))
    return [node.text for node in svg.findall(".//{*}text")]


def test_examples_regenerate_as_packaged(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/learn/make_illustrations.py"
    generators = runpy.run_path(str(script))
    for name in ("workspace_writers", "neural_input_shapes"):
        draw = generators[name]
        assert draw in generators["FIGURES"]
        monkeypatch.setitem(draw.__globals__, "OUT", tmp_path)
        expected = course_resource(f"illustrations/{name}.svg")
        for _ in range(2):
            draw()
            assert (tmp_path / f"{name}.svg").read_text(encoding="utf-8") == expected


def test_one_rgb_frame_then_a_batch_of_four():
    quiz = load_checks()["ml_01_neural_networks_practice"]
    question = next(q for q in quiz["questions"] if q["id"] == "tensor_batch")
    answer = next(o for o in question["options"] if o["id"] == question["correct"])
    stimulus = next(s for s in quiz["stimuli"] if s["id"] == question["stimulus_id"])
    lesson = course_resource("foundations/ml_01_neural_networks.md")
    assert stimulus["image"] in lesson
    labels = _labels("neural_input_shapes")
    axes = {"B": 4, "C": 3, "H": 128, "W": 128}
    for row, order in zip(stimulus["table"]["rows"], ("HWC", "CHW", "BCHW"), strict=True):
        shape = " × ".join(str(axes[axis]) for axis in order)
        assert row[0].endswith(order) and row[1] == shape
        assert shape in lesson and shape in labels and row[2] in labels
        assert sum(label.endswith("· " + order) for label in labels) == 1
    assert answer["text"] == str([axes[axis] for axis in "BCHW"])


def test_yolo_comparison_examples_are_defined():
    lesson = course_resource("foundations/yolo_01_overview.md")
    terms = load_glossary()
    for name, examples in (("baseline", ("8 из 100", "12 мс")), ("splits", ("train", "val", "test")),
                           ("benchmark", ("на одном устройстве", "порог"))):
        assert name in glossary_refs(lesson)
        for example in examples:
            assert example in lesson and example in terms[name]["definition"]


def test_workspace_figure_explains_empty_models_and_release():
    _, units = load_catalog()
    unit = units["st_01_workspace"]
    lesson = course_resource(unit["source"])
    assert "illustrations/workspace_writers.svg" in lesson
    labels = _labels("workspace_writers")
    assert "smartrain deploy ." in labels and any("models/ пока пусто" in s for s in labels)
    release = labels.index("smartrain model release --run …")
    assert labels[release + 1:release + 4] == ["Переносит весь каталог запуска", "runs/", "models/"]
    assert all(any(name in label for label in labels) for name in ("registry models-add", "registry models-list"))
    for text in (lesson, unit["project"]["first_step"], unit["operator_intro"], unit["engineer_intro"]):
        assert "D:/vision/fasteners" in text
    assert "Открыть папку урока" in lesson and "Открыть папку результата" in lesson


def test_workspace_steps_keep_the_project_separate_from_check_results(tmp_path, monkeypatch):
    monkeypatch.delenv("SMART_TRAIN_WORKSPACE", raising=False)
    ws = LearningWorkspace(tmp_path)
    uid = "st_01_workspace"
    root = ws.create_project(uid)
    path = root / "README.md"
    original = path.read_text(encoding="utf-8")
    assert original.count("REPLACE_ME") == 3 and "без изменений" in original
    first = ws.run_check(unit_id=uid, device="cpu")
    assert first["ok"] and first["phase"] == "practice"
    snapshot = Path(first["result_path"])
    assert snapshot != root
    for name in ("raw_data", "datasets", "runs", "analytics", "models"):
        assert (snapshot / name).is_dir() and not (root / name).exists()
    assert not list((snapshot / "models").iterdir())
    second = ws.run_check(unit_id=uid, device="cpu")
    assert not second["ok"] and second["phase"] == "transfer" and "workspace_check.source" in second["detail"]
    answer = original
    for field, value in (("source", "raw_data"), ("working_data", "datasets"), ("results", "runs")):
        assert f"{field}: REPLACE_ME # learn-edit:{field}" in original
        answer = answer.replace(f"{field}: REPLACE_ME", f"{field}: {value}")
    path.write_text(answer, encoding="utf-8")
    assert ws.run_check(unit_id=uid, device="cpu")["ok"]
    reopened = LearningWorkspace(tmp_path)
    assert reopened.create_project(uid) == root
    assert path.read_text(encoding="utf-8") == answer
    assert reopened.unit_view(uid)["mastered"]
    reopened.new_attempt(uid, "operator")
    assert (reopened.create_project(uid) / "README.md").read_text(encoding="utf-8") == original
    assert path.read_text(encoding="utf-8") == answer
