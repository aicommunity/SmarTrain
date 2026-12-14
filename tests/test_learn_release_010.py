"""Regression cases for the public 0.0.9 course audit, without model training."""

import hashlib
import json
import shutil

import pytest

from smartrain.services.learn import export_dependencies as deps
from smartrain.services.learn import workspace as storage
from smartrain.services.learn.runner import copy_project
from smartrain.services.learn.training_inputs import analysis_pair, prepare_dataset, remember_run
from smartrain.services.learn.workspace import LearningError, LearningWorkspace


def test_analysis_pair_survives_copy_but_not_changed_inputs(tmp_path):
    root = tmp_path / "short"
    dataset = root / "raw_data/learn_demo"
    dataset.mkdir(parents=True)
    (dataset / "data.yaml").write_text(f"path: {dataset.as_posix()}\nnames: [helmet, vest]\n")
    dataset_id = prepare_dataset(dataset)
    assert "path:" not in (dataset / "data.yaml").read_text()
    pair = {}
    for size in (64, 96):
        rel = f"runs/learn_demo/run_{size}"
        run = root / rel
        run.mkdir(parents=True)
        (run / "best.pt").write_bytes(b"real")
        remember_run(run, dataset_id)
        pair[f"imgsz_{size}"] = rel
    (root / "analytics").mkdir()
    (root / "analytics/comparison_runs.json").write_text(json.dumps(pair))
    copy = shutil.copytree(root, tmp_path / "another-much-longer-location")
    assert analysis_pair(root, copy) == analysis_pair(root, root)
    checkpoint = copy / pair["imgsz_64"] / "best.pt"
    checkpoint.write_bytes(b"fake")
    with pytest.raises(ValueError):
        analysis_pair(root, copy)
    checkpoint.unlink()
    with pytest.raises(ValueError):
        analysis_pair(root, copy)


def test_old_script_needs_consent_and_digest(tmp_path, monkeypatch):
    workspace = LearningWorkspace(tmp_path)
    unit = "st_05_analyze"
    folder = workspace.create_project(unit, "operator")
    script = folder / "setup_and_analyze.py"
    initial = script.read_bytes()
    answer = folder / "analysis_answer.json"
    answer.write_bytes(b'{"selected_run": "original"}')
    legacy = b"# old starter\r\n"
    monkeypatch.setitem(storage._LEGACY_STARTERS, unit, [script.name, hashlib.sha256(b"# old starter\n").hexdigest()])
    script.write_bytes(legacy)
    info = workspace.starter_update(unit, "operator")
    assert info["unchanged"]
    script.write_bytes(b"# own edits")
    with pytest.raises(LearningError):
        workspace.update_starter(unit, "operator", info["sha256"])
    assert script.read_bytes() == b"# own edits"
    script.write_bytes(legacy)
    result = workspace.update_starter(unit, "operator", info["sha256"])
    assert (folder / result["backup"]).read_bytes() == legacy
    assert script.read_bytes().replace(b"\r\n", b"\n") == initial.replace(b"\r\n", b"\n")
    assert json.loads(answer.read_bytes())["selected_run"] == "original"


def test_reuse_excludes_old_test_and_registry(tmp_path):
    workspace = LearningWorkspace(tmp_path)
    root = workspace.create_project("st_06_test_registry", "operator")
    run = root / "runs/learn_demo/one"
    (run / "tests").mkdir(parents=True)
    (run / "tests/results.csv").write_bytes(b"old")
    (run / "best.pt").write_bytes(b"input")
    (root / "registry_selection.json").write_text("{}")
    manifest = workspace.project_manifest("st_06_test_registry")
    snapshot = copy_project(root, tmp_path / "snap", include_patterns=manifest["input_patterns"],
                            clean_paths=manifest["check_clean_paths"])
    assert (snapshot / "runs/learn_demo/one/best.pt").is_file()
    assert not list(snapshot.rglob("results.csv"))
    assert not (snapshot / "registry_selection.json").exists()


@pytest.mark.parametrize("missing", ["onnx", "onnxruntime", "both"])
def test_export_guidance(missing, monkeypatch):
    def load(name):
        if name == missing or missing == "both":
            raise ModuleNotFoundError(name, name=name)
        return object()
    monkeypatch.delenv("SMARTRAIN_RUNTIME_MANIFEST", raising=False)
    monkeypatch.setattr(deps.importlib, "import_module", load)
    with pytest.raises(RuntimeError, match="smartrain.+learn-export"):
        deps.require_export()
    monkeypatch.setenv("SMARTRAIN_RUNTIME_MANIFEST", "managed")
    with pytest.raises(RuntimeError, match="Починить"):
        deps.require_export()


def test_dataset_targets_match_task(tmp_path):
    data = LearningWorkspace(tmp_path).read_code("ult_01_dataset", "operator")
    assert [row["id"] for row in data["edit_targets"]] == ["path", "val"]
    assert "helmet" in data["content"] and "vest" in data["content"]
