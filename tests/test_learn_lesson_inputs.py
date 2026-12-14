import hashlib
import json

import pytest

from smartrain.services.learn.demo_dataset import GENERATOR_VERSION
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.lesson_inputs import checkpoint_options, selected_checkpoint
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningWorkspace


def test_selected_checkpoint_is_explicit_and_hash_bound(tmp_path):
    fallback = tmp_path / "runs/best.pt"
    assert selected_checkpoint(tmp_path, fallback) == fallback
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    checkpoint = inputs / "checkpoint.pt"
    checkpoint.write_bytes(b"selected weights")
    (inputs / "checkpoint.json").write_text(json.dumps({
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "generator_version": GENERATOR_VERSION,
    }))
    assert selected_checkpoint(tmp_path, fallback) == checkpoint
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="изменён"):
        selected_checkpoint(tmp_path, fallback)


def test_checkpoint_picker_filters_incompatible_data_and_never_uses_first_pt(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    jobs = JobManager(workspace, RunSession())
    project = workspace.state_dir / "results/job-a/p"
    weights = project / "runs/detect/learn_train/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    manifest = project / "dataset/dataset_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"generator_version": GENERATOR_VERSION - 1, "class_names": ["helmet", "vest"]}))
    jobs._write({"job_id": "job-a", "unit_id": "ult_02_train", "track": "operator", "state": "passed",
                 "result": {"result_path": str(project)}})
    assert checkpoint_options(workspace, jobs, "ult_03_val", "operator") == []
    manifest.write_text(json.dumps({"generator_version": GENERATOR_VERSION, "class_names": ["helmet", "vest"]}))
    assert checkpoint_options(workspace, jobs, "ult_03_val", "operator")[0]["job_id"] == "job-a"
    assert checkpoint_options(workspace, jobs, "ult_03_val", "engineer") == []
