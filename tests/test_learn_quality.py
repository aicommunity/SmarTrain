from __future__ import annotations

import json
import re

import pytest

from scripts.learn.quiz_audit import audit
from smartrain.services.learn.catalog import load_catalog
from smartrain.services.learn.http_service import LearningService, public_payload
from smartrain.services.learn.preview import text_preview
from smartrain.services.learn.resources import course_resource
from smartrain.services.learn.workspace import LearningError, LearningWorkspace


@pytest.mark.learn
def test_lesson_json_examples_are_parseable():
    for unit in load_catalog()[1].values():
        markdown = course_resource(unit["source"])
        for snippet in re.findall(r"^```json\n(.*?)^```", markdown, re.M | re.S):
            assert isinstance(json.loads(snippet), (list, dict)), unit["id"]


def test_quiz_quality_budget():
    report = audit()
    all_q = report["groups"]["all"]
    assert all_q["count"] == 109 and all(row["options"] == 4 for row in report["questions"])
    assert not all_q["missing_hint"] and not all_q["missing_why"]
    assert .85 <= all_q["mean_ratio"] <= 1.15
    assert max(all_q["longest"], all_q["shortest"]) <= .35 * all_q["count"]
    assert all_q["extreme"] <= 5 and all(21 <= n <= 34 for n in all_q["positions"])
    for key, group in report["groups"].items():
        assert max(group["positions"]) < group["count"]
        if key in {"task", "self_check"}:
            assert max(group["longest"], group["shortest"]) <= .4 * group["count"]


def test_only_latest_incorrect_optional_answer_has_a_review(tmp_path):
    w = LearningWorkspace(tmp_path)
    uid = "lab_02_knobs"
    w.create_project(uid)
    questions = w.checks[w.get_unit(uid)["self_check"]]["questions"]
    choices = {q["id"]: q["correct"] for q in questions}
    choices["imgsz_cost"] = "b"
    before = w.load_progress()["mastered"]
    result = w.self_check(uid, "operator", choices)
    assert result["correct"] == 4 and result["total"] == 5
    wrong = result["diagnostics"][1]
    assert wrong["hint"] and not {"explanation", "expected_text", "selected_why", "expected"} & wrong.keys()
    rid = result["submission_id"]
    assert w.review_self_check(uid, "operator", "imgsz_cost", rid)["answer"]
    for lesson, question in ((uid, "one_change"), ("ml_01_neural_networks", "inference")):
        with pytest.raises(LearningError):
            w.review_self_check(lesson, "operator", question, rid)
    w.self_check(uid, "operator", choices)
    with pytest.raises(LearningError):
        w.review_self_check(uid, "operator", "imgsz_cost", rid)
    assert w.load_progress()["mastered"] == before


def test_changed_required_quiz_requires_new_pass_but_retry_preserves_it(tmp_path):
    w = LearningWorkspace(tmp_path)
    uid = "ml_01_neural_networks"
    task = w.get_unit(uid)["task"]
    choices = {q["id"]: q["correct"] for q in w.checks[task]["questions"]}
    assert w.run_check(task, unit_id=uid, track="operator", answers=choices)["ok"]
    p = w.load_progress()
    old = p["quiz_history"]["operator:" + uid]["practice"]
    old.pop("editorial_version", None)
    old["diagnostics"] = [{"question_id": "q", "correct": False, "expected_text": "SECRET",
                            "explanation": "SECRET", "selected_why": "SECRET"}]
    p["verified_files"]["operator:" + uid].pop("editorial_version")
    w.save_progress(p)
    assert "SECRET" not in str(public_payload({"jobs": [p]}))
    w = LearningWorkspace(tmp_path)
    view = w.unit_view(uid, "operator")
    assert not view["mastered"] and not view["quiz_history"] and view["needs_recheck"]
    assert not w.status()["mastered"]
    assert w.run_check(task, unit_id=uid, track="operator", answers=choices)["ok"]
    assert not w.unit_view(uid, "operator")["needs_recheck"]
    choices["confidence"] = "a"
    assert not w.run_check(task, unit_id=uid, track="operator", answers=choices)["ok"]
    assert w.unit_view(uid, "operator")["mastered"]


def test_csv_preview_multiline_and_historical_results_never_fall_back(tmp_path):
    file = tmp_path / "test.csv"
    file.write_bytes(b'code,comment\r\n001,"one,\ntwo"\r\n' + b"x,y\n" * 203)
    result = text_preview(file)
    assert result["records"][1] == ["001", "one,\ntwo"]
    assert result["rows_shown"] == 200 and result["truncation_reason"] == "row_limit"
    assert result["raw_text"].startswith('code,comment\r\n001,"one,\ntwo"')
    service = LearningService(LearningWorkspace(tmp_path))
    uid = "st_01_workspace"
    folder = service.workspace.create_project(uid)
    service.jobs._write({"job_id": "abcdef01", "state": "passed", "project_path": str(folder)})
    with pytest.raises(LearningError):
        service._job_root("abcdef01")
    with pytest.raises(LearningError) as error:
        service.workspace.open_project_folder(uid, "operator", "bad-attempt")
    assert error.value.status == 409
    with pytest.raises(LearningError) as error:
        service.workspace.open_external_file(uid, "operator", "README.md", "bad-attempt")
    assert error.value.status == 409


def test_reset_preserves_projects_attempts_and_backup(tmp_path):
    import json
    from pathlib import Path

    from smartrain.services.learn.jobs import WorkspaceJobLease

    w = LearningWorkspace(tmp_path)
    uid = "ml_01_neural_networks"
    task = w.get_unit(uid)["task"]
    choices = {q["id"]: q["correct"] for q in w.checks[task]["questions"]}
    assert w.run_check(task, unit_id=uid, track="operator", answers=choices)["ok"]
    w.new_attempt("st_01_workspace", "operator")
    source = w.create_project("st_01_workspace") / "README.md"
    source.write_text("learner")
    old = w.load_progress()
    view = w.unit_view(uid)
    with WorkspaceJobLease(w), pytest.raises(LearningError) as err:
        w.reset_progress()
    assert err.value.status == 409
    backup = w.reset_progress()["backup"]
    assert uid in json.loads(Path(backup).read_text(encoding="utf-8"))["mastered"]
    fresh = LearningWorkspace(tmp_path)
    assert not fresh.status()["mastered"] and not fresh.load_progress()["quiz_history"]
    assert fresh.unit_view(uid)["quiz_context"] != view["quiz_context"]
    assert source.read_text() == "learner" and fresh.load_progress()["attempts"] == old["attempts"]


def test_installer_reset_respects_service_lock_and_empty_roots(tmp_path):
    import subprocess
    import sys

    from smartrain.services.learn.reset import reset_after_install
    from smartrain.services.learn.state_lock import StateLock

    root = tmp_path / "Learn тест"
    reset_after_install(root)
    assert not root.exists()
    w = LearningWorkspace(root)
    w.reveal_hint("st_01_workspace", "operator")
    command = [sys.executable, "-m", "smartrain.services.learn.reset", "--root", str(root), "--confirm"]
    with StateLock(w.state_dir / "service.lock", timeout=0):
        busy = subprocess.run(command, capture_output=True, timeout=30)
        assert busy.returncode and b"TimeoutError" in busy.stderr
    assert w.load_progress()["hints_used"]
    subprocess.run(command, check=True, timeout=30)
    assert not w.load_progress()["hints_used"]
    assert len(list(w.state_dir.glob("progress-before-reset-*.json"))) == 1
