"""Learn keeps its part of deep SmarTrain paths short enough for Windows without long paths."""
from __future__ import annotations

from pathlib import Path

import pytest

from smartrain.services.learn import TRACKS
from smartrain.services.learn.catalog import load_catalog
from smartrain.services.learn.execution_profile import _PROFILES
from smartrain.services.learn.result_layout import (
    DEEPEST_PROJECT_PATH,
    RESULT_PROJECT_DIRNAME,
    WINDOWS_PATH_LIMIT,
    new_result_dir,
    path_budget,
)
from smartrain.services.learn.workspace import LearningWorkspace
from smartrain.services.train_runtime_helpers import build_model_weights_stem, build_run_name

pytestmark = pytest.mark.learn

_, UNITS = load_catalog()
# A typical default root: Documents\SmarTrain\Learn for a 9-character user name.
DEFAULT_ROOT = "C:\\Users\\Bakhshiev\\Documents\\SmarTrain\\Learn"


def test_deepest_project_path_matches_smartrain_naming_for_course_parameters() -> None:
    epochs = {int(profile["epochs"]) for profile in _PROFILES.values()}
    deepest = 0
    for image_size in (64, 96):
        for epoch_count in epochs:
            run = build_run_name("ultralytics", "yolo11n.pt", epoch_count, 16, "fa9bd979", img_size=image_size)
            stem = build_model_weights_stem("detect", "yolo11n.pt", epoch_count, 16, image_size)
            deepest = max(deepest, len(f"/runs/learn_demo/{run}/tests/test-ultralytics/perf_{stem}.json"))
    assert DEEPEST_PROJECT_PATH == deepest


def test_default_documents_root_fits_checks_and_later_attempts() -> None:
    budget = path_budget(DEFAULT_ROOT, UNITS, tracks=TRACKS, long_paths=False)
    assert budget["ok"], budget
    assert budget["longest_check_path"] <= WINDOWS_PATH_LIMIT
    assert budget["longest_run_path"] <= WINDOWS_PATH_LIMIT
    assert budget["longest_replay_check_path"] <= WINDOWS_PATH_LIMIT
    # The old layout (results/<32-character job id>/project) did not fit under this root.
    old_check = len(DEFAULT_ROOT) + len("/.smartrain-learn/results/") + 32 + len("/project/") + DEEPEST_PROJECT_PATH
    assert old_check > WINDOWS_PATH_LIMIT
    # A naive nested replay layout (r/<16-hex>/.smartrain-learn/results/<8-hex>/p) also overflowed MAX_PATH.
    old_replay = len(DEFAULT_ROOT) + len("/.smartrain-learn/r/") + 16 + len("/.smartrain-learn/results/") + 8 + len("/p/") + DEEPEST_PROJECT_PATH
    assert old_replay > WINDOWS_PATH_LIMIT


def test_too_long_root_is_reported_with_advice_unless_long_paths_are_enabled() -> None:
    long_root = "C:\\Users\\Bakhshiev\\OneDrive\\Документы\\Учёба\\SmarTrain\\Learn"
    budget = path_budget(long_root, UNITS, tracks=TRACKS, long_paths=False)
    assert budget["ok"] is False
    assert "SMART_TRAIN_LEARN_ROOT" in budget["message"] and "LongPathsEnabled" in budget["message"]
    assert budget["max_root_length"] < len(long_root)
    assert path_budget(long_root, UNITS, tracks=TRACKS, long_paths=True)["ok"] is True


def test_new_result_dir_is_short_and_never_reuses_a_folder(tmp_path) -> None:
    results = tmp_path / "results"
    job_id = "0123456789abcdef0123456789abcdef"
    first = new_result_dir(results, job_id)
    assert first.name == "01234567"
    first.mkdir()
    assert new_result_dir(results, job_id).name == "0123456789ab"


def test_check_copy_and_new_attempt_use_the_short_layout(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    code = workspace.read_code("ult_01_dataset", "operator")
    content = code["content"].replace("REPLACE_ME", ".").replace("broken/images", "val/images")
    workspace.save_code("ult_01_dataset", content, code["sha256"], "operator", "dataset/data.yaml")
    result = workspace.run_check("ult_01_dataset_practice", track="operator", unit_id="ult_01_dataset")
    assert result["ok"], result.get("detail")
    result_path = Path(result["result_path"])
    assert result_path.name == RESULT_PROJECT_DIRNAME
    assert result_path.parent.parent == (workspace.state_dir / "results").resolve()
    assert len(result_path.parent.name) == 8 and result["job_id"].startswith(result_path.parent.name)
    assert (result_path.parent / "job.json").is_file()

    attempt = workspace.new_attempt("ult_01_dataset", "operator", "dataset/data.yaml", content)
    assert workspace.project_dir("ult_01_dataset", "operator") == \
        workspace.root / "work" / "operator" / "ult_01_dataset" / "attempts" / "02"
    assert attempt["branched"] is True


def test_status_and_doctor_report_the_path_budget(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    assert workspace.status()["paths"] == workspace.path_budget()
    assert set(workspace.path_budget()) >= {"ok", "message", "max_root_length", "long_paths_enabled"}
