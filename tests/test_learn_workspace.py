from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from smartrain.services.learn.workspace import LearningConflict, LearningError, LearningWorkspace

pytestmark = pytest.mark.learn

ULT01_LABEL = "dataset/test/labels/test_8.txt"
ULT01_ROW = "1 0.7422 0.6133 0.1719 0.1953\n"


def test_manifest_selects_explicit_editor_file_and_run_command(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    view = workspace.unit_view("st_02_scan", "operator")
    code = workspace.read_code("st_02_scan", "operator")
    assert view["default_file"] == "setup_and_scan.py"
    assert code["relative_path"] == "setup_and_scan.py"
    assert code["editable"] is True
    assert workspace.run_argv("st_02_scan", "operator")[-1].endswith("setup_and_scan.py")


def test_run_check_writes_server_owned_exercise_report_with_job_and_input_context(tmp_path) -> None:
    from smartrain.services.learn.catalog import load_checks

    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("ml_01_neural_networks", "operator")
    attempt_id = workspace.load_progress()["active_attempts"]["operator:ml_01_neural_networks"]
    check = load_checks()["ml_01_neural_networks_practice"]
    answers = {question["id"]: question["correct"] for question in check["questions"]}
    job_id = "server-owned-report-test"

    result = workspace.run_check(
        check["id"], track="operator", unit_id="ml_01_neural_networks", attempt_id=attempt_id,
        phase="practice", answers=answers, job_id=job_id,
    )

    report_path = Path(result["result_path"]) / result["exercise_report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert result["ok"] is True
    assert result["exercise_report"].endswith("learn-result.json")
    assert report["job_id"] == job_id
    assert report["attempt_id"] == attempt_id
    assert report["unit_id"] == "ml_01_neural_networks"
    assert report["exercise_version"] == workspace.get_unit("ml_01_neural_networks")["version"]
    assert report["check_version"] == check["version"]
    assert report["inputs"]["source_fingerprint"] == result["input_fingerprint"]
    assert report["observations"]["ok"] is True
    assert report["artifacts"] == []


def test_exercise_report_hashes_only_declared_result_artifacts(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    results = tmp_path / "results" / "project"
    passport = results / "datasets" / "learn_demo" / "dataset_passport.json"
    passport.parent.mkdir(parents=True)
    passport.write_text('{"frames": 36}\n', encoding="utf-8")
    (results / "private-note.txt").write_text("not a declared artifact", encoding="utf-8")

    artifacts = workspace._exercise_artifacts(results, "st_02_scan")

    assert len(artifacts) == 1
    assert artifacts[0]["path"] == "datasets/learn_demo/dataset_passport.json"
    assert artifacts[0]["sha256"] == hashlib.sha256(passport.read_bytes()).hexdigest()


def test_legacy_track_ids_resolve_to_one_shared_lesson_intro(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")

    operator = workspace.unit_view("ml_02_vision_tasks", "operator")
    engineer = workspace.unit_view("ml_02_vision_tasks", "engineer")

    assert operator["intro"] == engineer["intro"] == operator["objective"]
    assert operator["track"] == "operator"
    assert engineer["track"] == "engineer"


def test_declared_input_files_change_the_attempt_fingerprint(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    folder = workspace.create_project("st_02_scan", "operator")
    data_file = folder / "raw_data" / "learn_demo" / "data.yaml"
    data_file.parent.mkdir(parents=True)
    data_file.write_text("names: [helmet, vest]\n", encoding="utf-8")
    unit = workspace.get_unit("st_02_scan")
    before = workspace._source_fingerprint(folder, unit)
    data_file.write_text("names: [helmet, vest, cone]\n", encoding="utf-8")
    assert workspace._source_fingerprint(folder, unit) != before


def test_dataset_fingerprint_ignores_editable_parameters_but_tracks_data(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    folder = workspace.create_project("ult_02_train", "operator")
    data = folder / "dataset" / "train" / "images" / "frame.jpg"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_bytes(b"first frame")
    unit = workspace.get_unit("ult_02_train")
    before = workspace._data_fingerprint(folder, unit)
    script = folder / "train.py"
    script.write_text(script.read_text(encoding="utf-8").replace("default=64", "default=96"), encoding="utf-8")

    assert workspace._data_fingerprint(folder, unit) == before
    data.write_bytes(b"different frame")
    assert workspace._data_fingerprint(folder, unit) != before


def test_dataset_lesson_has_generated_data_and_validator_does_not_rewrite_yaml(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    folder = workspace.create_project("ult_01_dataset", "operator")
    yaml_path = folder / "dataset" / "data.yaml"
    original = yaml_path.read_bytes()
    assert list((folder / "dataset" / "train" / "images").glob("*.jpg"))
    workspace.create_project("ult_01_dataset", "operator")
    assert yaml_path.read_bytes() == original


def test_save_is_atomic_and_external_edit_returns_conflict(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    code = workspace.read_code("ult_01_dataset", "operator")
    updated = code["content"].replace("REPLACE_ME", ".")
    saved = workspace.save_code("ult_01_dataset", updated, code["sha256"], "operator", "dataset/data.yaml")
    assert saved["sha256"] == hashlib.sha256(updated.encode("utf-8")).hexdigest()
    path = workspace.project_dir("ult_01_dataset", "operator") / "dataset" / "data.yaml"
    path.write_text("path: outside\n", encoding="utf-8")
    with pytest.raises(LearningConflict):
        workspace.save_code("ult_01_dataset", "browser draft", saved["sha256"], "operator", "dataset/data.yaml")
    assert path.read_text(encoding="utf-8") == "path: outside\n"


def test_conflict_branch_creates_separate_attempt_and_preserves_old_project(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    original = workspace.read_code("st_02_scan", "operator")
    original_bytes = (workspace.root / "work/operator/st_02_scan/setup_and_scan.py").read_bytes()
    browser_text = original["content"] + "\n# learner draft\n"
    attempt = workspace.new_attempt("st_02_scan", "operator", "setup_and_scan.py", browser_text)
    assert attempt["branched"] is True
    assert attempt["code"]["content"] == browser_text
    assert workspace.project_dir("st_02_scan", "operator") == workspace.root / "work/operator/st_02_scan/attempts/02"
    assert (workspace.root / "work/operator/st_02_scan/setup_and_scan.py").read_bytes() == original_bytes


def test_registered_attempt_can_be_activated_without_moving_its_files(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    first_folder = workspace.create_project("st_02_scan", "operator")
    first_id = workspace.load_progress()["active_attempts"]["operator:st_02_scan"]
    second = workspace.new_attempt("st_02_scan", "operator")
    second_bytes = (Path(second["path"]) / "setup_and_scan.py").read_bytes()

    activated = workspace.activate_attempt("st_02_scan", "operator", first_id)

    assert activated["attempt_id"] == first_id
    assert workspace.project_dir("st_02_scan", "operator") == first_folder.resolve()
    assert workspace.load_progress()["active_attempts"]["operator:st_02_scan"] == first_id
    assert (Path(second["path"]) / "setup_and_scan.py").read_bytes() == second_bytes
    with pytest.raises(LearningError, match="не зарегистрирована"):
        workspace.activate_attempt("st_02_scan", "operator", "operator:st_02_scan:attempt-999")


def test_quiz_is_not_given_an_editor_or_python_runner(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    code = workspace.read_code("ml_01_neural_networks", "operator")
    assert code["editable"] is False
    with pytest.raises(LearningError):
        workspace.run_argv("ml_01_neural_networks", "operator")


def test_check_stays_bound_to_the_attempt_phase_and_inputs_from_start(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    original_folder = workspace.create_project("ml_01_neural_networks", "operator")
    original_id = workspace.load_progress()["active_attempts"]["operator:ml_01_neural_networks"]
    fingerprint = workspace._source_fingerprint(original_folder, workspace.get_unit("ml_01_neural_networks"))

    newer = workspace.new_attempt("ml_01_neural_networks", "operator")
    assert newer["attempt_id"] != original_id
    result = workspace.run_check(
        "ml_01_neural_networks_practice", track="operator", unit_id="ml_01_neural_networks",
        attempt_id=original_id, phase="practice", expected_input_fingerprint=fingerprint,
        answers={"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                 "small_detail": "a", "inference": "a", "confidence": "b"},
    )

    progress = workspace.load_progress()
    key = "operator:ml_01_neural_networks"
    assert result["ok"] is True
    assert result["attempt_id"] == original_id
    assert result["phase"] == "practice"
    assert progress["active_attempts"][key] == newer["attempt_id"]
    assert progress["verified_files"][key]["attempt_id"] == original_id
    assert progress["verified_files"][key]["check_version"] == 2
    assert workspace.unit_view("ml_01_neural_networks", "operator")["needs_recheck"] is True


def test_check_result_uses_the_async_job_id_for_its_result_directory(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("ml_01_neural_networks", "operator")
    job_id = "a" * 32

    result = workspace.run_check(
        "ml_01_neural_networks_practice", track="operator", unit_id="ml_01_neural_networks",
        phase="practice", job_id=job_id,
        answers={"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                 "small_detail": "a", "inference": "a", "confidence": "b"},
    )

    assert result["job_id"] == job_id
    # The folder is the job id's 8-character prefix: deep SmarTrain runs must fit Windows paths.
    assert Path(result["result_path"]) == workspace.state_dir / "results" / job_id[:8]
    assert (workspace.state_dir / "results" / job_id[:8] / "job.json").is_file()


def test_changed_lesson_version_requires_full_quiz_again(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    folder = workspace.create_project("ml_01_neural_networks", "operator")
    key = "operator:ml_01_neural_networks"
    progress = workspace.load_progress()
    attempt_id = progress["active_attempts"][key]
    fingerprint = workspace._source_fingerprint(folder, workspace.get_unit("ml_01_neural_networks"))
    progress["tracks"]["operator"]["completed"].append("ml_01_neural_networks")
    progress["tracks"]["operator"]["mastered"].append("ml_01_neural_networks")
    progress["verified_files"][key] = {
        "task_id": "ml_01_neural_networks_practice", "unit_version": 1,
        "input_fingerprint": fingerprint, "attempt_id": attempt_id, "phase": "practice",
    }
    workspace.save_progress(progress)

    old_progress = workspace.unit_view("ml_01_neural_networks", "operator")
    assert old_progress["needs_recheck"] is True
    assert old_progress["phase"] == "practice"
    practice = workspace.run_check(
        "ml_01_neural_networks_practice", track="operator", unit_id="ml_01_neural_networks",
        answers={"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                 "small_detail": "a", "inference": "a", "confidence": "b"},
    )
    assert practice["ok"]
    view = workspace.unit_view("ml_01_neural_networks", "operator")
    assert view["mastered"] is True
    assert view["needs_recheck"] is False


def test_new_check_version_invalidates_an_old_success(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    folder = workspace.create_project("ult_01_dataset", "operator")
    unit = workspace.get_unit("ult_01_dataset")
    key = "operator:ult_01_dataset"
    attempt_id = workspace.load_progress()["active_attempts"][key]
    progress = workspace.load_progress()
    progress["tracks"]["operator"]["completed"].append("ult_01_dataset")
    progress["tracks"]["operator"]["mastered"].append("ult_01_dataset")
    progress["verified_files"][key] = {
        "task_id": "ult_01_dataset_practice", "check_version": 1,
        "unit_version": unit.get("version", 1),
        "input_fingerprint": workspace._source_fingerprint(folder, unit),
        "attempt_id": attempt_id, "phase": "practice",
    }
    workspace.save_progress(progress)
    workspace.checks["ult_01_dataset_practice"]["version"] = 2

    view = workspace.unit_view("ult_01_dataset", "operator")

    assert view["needs_recheck"] is True
    assert view["phase"] == "practice"


def test_transfer_edit_keeps_transfer_phase_and_requires_its_check(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    code = workspace.read_code("ult_01_dataset", "operator")
    content = code["content"].replace("REPLACE_ME", ".").replace("broken/images", "val/images")
    workspace.save_code("ult_01_dataset", content, code["sha256"], "operator", "dataset/data.yaml")
    practice = workspace.run_check("ult_01_dataset_practice", track="operator", unit_id="ult_01_dataset")
    assert practice["ok"]

    label = workspace.read_code("ult_01_dataset", "operator", ULT01_LABEL)
    workspace.save_code("ult_01_dataset", label["content"] + ULT01_ROW, label["sha256"], "operator", ULT01_LABEL)
    view = workspace.unit_view("ult_01_dataset", "operator")
    assert view["phase"] == "transfer"
    assert view["task_id"] == "ult_01_dataset_transfer"
    assert view["needs_recheck"] is True
    passed = workspace.run_check("ult_01_dataset_transfer", track="operator", unit_id="ult_01_dataset")
    assert passed["ok"]
    assert workspace.unit_view("ult_01_dataset", "operator")["needs_recheck"] is False


def test_dataset_practice_and_transfer_validate_saved_yaml_without_syncing_results(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    code = workspace.read_code("ult_01_dataset", "operator")
    project_file = workspace.project_dir("ult_01_dataset", "operator") / "dataset" / "data.yaml"
    original = project_file.read_bytes()
    failed = workspace.run_check("ult_01_dataset_practice", track="operator", unit_id="ult_01_dataset")
    assert failed["ok"] is False
    assert project_file.read_bytes() == original

    content = code["content"].replace("REPLACE_ME", ".").replace("broken/images", "val/images")
    content = content.replace("class_0", "helmet").replace("class_1", "vest")
    workspace.save_code("ult_01_dataset", content, code["sha256"], "operator", "dataset/data.yaml")
    passed = workspace.run_check("ult_01_dataset_practice", track="operator", unit_id="ult_01_dataset")
    assert passed["ok"] is True
    assert workspace.unit_view("ult_01_dataset", "operator")["phase"] == "transfer"
    assert project_file.read_bytes() == content.encode("utf-8")
    assert (Path(passed["result_path"]) / "dataset" / "data.yaml").is_file()

    # The practice solution alone must not confirm the skill: the transfer needs a hand-made label row.
    transfer = workspace.run_check("ult_01_dataset_transfer", track="operator", unit_id="ult_01_dataset")
    assert transfer["ok"] is False
    assert workspace.unit_view("ult_01_dataset", "operator")["mastered"] is False

    label = workspace.read_code("ult_01_dataset", "operator", ULT01_LABEL)
    # The frame keeps its helmet rows; only the vest row is missing and must be appended.
    rows = label["content"].splitlines()
    assert rows and all(row.startswith("0 ") for row in rows)
    workspace.save_code("ult_01_dataset", label["content"] + ULT01_ROW, label["sha256"], "operator", ULT01_LABEL)
    transfer = workspace.run_check("ult_01_dataset_transfer", track="operator", unit_id="ult_01_dataset")
    assert transfer["ok"] is True
    assert workspace.unit_view("ult_01_dataset", "operator")["mastered"] is True


def test_vscode_launcher_receives_flat_argv_and_preserves_its_label(tmp_path, monkeypatch):
    from types import SimpleNamespace

    workspace = LearningWorkspace(tmp_path / "learn")
    captured = []
    monkeypatch.setattr(workspace, "_vscode_commands", lambda path: [(["fake-code.exe", "--reuse-window", path], "VS Code fixture")])
    monkeypatch.setattr(workspace, "_idle_available", lambda: False)
    monkeypatch.setenv("DISPLAY", ":fixture")

    def launch(argv, **kwargs):
        captured.append(argv)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr("smartrain.services.learn.workspace.subprocess.Popen", launch)
    monkeypatch.setattr("smartrain.services.learn.workspace.time.sleep", lambda _: None)
    result = workspace.open_external_file("st_01_workspace")
    assert result["editor"] == "VS Code fixture"
    assert captured == [["fake-code.exe", "--reuse-window", result["path"]]]
