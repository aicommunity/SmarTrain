"""Regression checks for independent feedback without weakening Learn credit rules."""
from __future__ import annotations

import json
import runpy
import threading
import time
from pathlib import Path

import pytest

from smartrain.services.learn import checking, diagnostics, practice
from smartrain.services.learn.applied import AUDIT, COMPARE, DEFEND, verify
from smartrain.services.learn.applied_data import exercises, read, save
from smartrain.services.learn.applied_model import config
from smartrain.services.learn.applied_worker import trial_config
from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn
UNIT = "ult_04_predict"
PREDICT = "def predict_frames(model, sources, config): return model.predict(source=sources, **config)\n"
BROKEN = "def predict_frames(*args): raise ValueError(args)\n"
SUMMARY = "def summarize(frames): return dict(empty=-1)\n"


def _job(manager, kind, uid=AUDIT):
    task = manager.start(kind, uid, "operator", device="cpu")
    deadline = time.monotonic() + 40
    while task["state"] in {"queued", "running"} or manager._active == task["job_id"]:
        assert time.monotonic() < deadline, task
        time.sleep(0.03)
        task = manager.get(task["job_id"])
    return task


def test_python_calls_continue_after_exception_and_do_not_disclose_cases(tmp_path):
    source = tmp_path / "solution.py"
    source.write_text(BROKEN + SUMMARY, encoding="utf-8")
    private = [("summarize", [{"HIDDEN_INPUT.jpg": [1]}], {"empty": 897653}, [])]
    result = practice.probe_result(UNIT, tmp_path, extra=private)
    assert not result["ok"] and not result["diagnostics_truncated"]
    assert result["diagnostics_total"] == len(list(practice.cases(UNIT))) + 1
    assert {item["stage"] for item in result["diagnostics"]} == {"predict_frames", "summarize"}
    assert result["diagnostics"][0]["line"] == 1
    for token in ("HIDDEN_INPUT", "897653", "test frames", "ожидалось", "traceback", "args="):
        assert token not in str(result)
    source.write_text(PREDICT + SUMMARY, encoding="utf-8")
    result = practice.probe_result(UNIT, tmp_path)
    assert not result["ok"] and {item["stage"] for item in result["diagnostics"]} == {"summarize"}


@pytest.mark.parametrize("damage", ["missing", "extra", "wrong_order", "duplicate", "bool", "missing_value", "error"])
def test_invalid_worker_reply_never_passes(tmp_path, monkeypatch, damage):
    (tmp_path / "solution.py").write_text(PREDICT + SUMMARY, encoding="utf-8")

    def fake_worker(command, *, cwd, **kwargs):
        cases = json.loads((cwd / "cases.json").read_text(encoding="utf-8"))
        assert all(set(entry) == {"function", "args"} for entry in cases)
        rows = [dict(index=i, value=expected, events=events)
                for i, (_, _, expected, events) in enumerate(practice.cases(UNIT))]
        if damage == "missing":
            rows.pop()
        if damage == "extra":
            rows.append(rows[-1])
        if damage == "wrong_order":
            rows.reverse()
        if damage == "duplicate":
            rows[1]["index"] = 0
        if damage == "bool":
            rows[0]["index"] = False
        if damage == "missing_value":
            del rows[0]["value"]
        (cwd / "response.json").write_text(json.dumps(rows), encoding="utf-8")
        return {"ok": damage != "error", "stderr": "PRIVATE_VALUE"}

    monkeypatch.setattr(practice, "run_command", fake_worker)
    result = practice.probe_result(UNIT, tmp_path)
    assert not result["ok"] and result["not_checked"]
    assert result["diagnostics"][0]["code"] == "protocol"
    assert "PRIVATE_VALUE" not in repr(result)


@pytest.mark.parametrize("case", ["syntax", "cancelled", "timeout"])
def test_incomplete_programming_checks_stop_before_script(tmp_path, monkeypatch, case):
    script = "def syntax(:" if case == "syntax" else "while True: pass"
    (tmp_path / "solution.py").write_text(script, encoding="utf-8")
    monkeypatch.setattr(checking, "load_checks", lambda: {
        "unit": {"kind": "script_and_artifacts", "programming_unit": UNIT}})
    monkeypatch.setattr(checking, "run_python_script", lambda *a, **k: pytest.fail("No dependent execution"))
    cancel = threading.Event()
    if case == "cancelled":
        cancel.set()
    result = checking.check_task("unit", tmp_path, device="cpu", cancel_event=cancel, timeout_sec=0.25 if case == "timeout" else 8)
    assert not result["ok"] and result["diagnostics"][0]["code"] == case
    assert "predict_frames" in result["not_checked"] and "summarize" in result["not_checked"]
    assert result["status"] == {"syntax": 1, "cancelled": 4, "timeout": 3}[case]


def test_script_checks_multiple_conditions_in_one_execution(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("print('done')", encoding="utf-8")
    check = {"kind": "script_and_artifacts", "script": "main.py", "conditions": [
        {"kind": "file_exists", "path": "one.txt"}, {"kind": "stdout_contains", "expected": "HIDDEN"},
        {"kind": "file_exists", "path": "two.txt"}], "expect_files": ["three.txt"]}
    monkeypatch.setattr(checking, "load_checks", lambda: {"conditions": check})
    executions = []
    real = checking.run_python_script

    def count(*args, **kwargs):
        executions.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(checking, "run_python_script", count)
    result = checking.check_task("conditions", tmp_path, device="cpu")
    assert executions == [1] and not result["ok"] and result["diagnostics_total"] == 4
    assert "HIDDEN" not in str(result)
    (tmp_path / "one.txt").touch()
    result = checking.check_task("conditions", tmp_path, device="cpu")
    assert result["diagnostics_total"] == 3 and not result["ok"] and "one.txt" not in str(result)


def test_function_worker_keeps_expected_inputs_and_raw_results_private(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("def f(x):\n print(x)\n return x\n", encoding="utf-8")
    check = {"kind": "function_returns", "script": "main.py", "function": "f", "calls": [
        {"args": ["PRIVATE_INPUT"], "expected": "SECRET_ANSWER"}, {"args": [True], "expected": 1}]}
    monkeypatch.setattr(checking, "load_checks", lambda: {"functions": check})
    streamed = []
    result = checking.check_task("functions", tmp_path, device="cpu", output_callback=lambda _, chunk: streamed.append(chunk))
    assert not result["ok"] and result["diagnostics_total"] == 2 and not streamed
    assert "PRIVATE_INPUT" not in str(result) and "SECRET_ANSWER" not in str(result)


def test_probe_history_and_no_credit_after_success(tmp_path):
    ws = LearningWorkspace(tmp_path)
    source = ws.create_project(UNIT) / "solution.py"
    source.write_text(BROKEN + SUMMARY, encoding="utf-8")
    manager = JobManager(ws, RunSession())
    job = _job(manager, "probe", UNIT)
    assert job["state"] == "failed" and job["result"]["diagnostics_total"] == 7
    source.write_text(runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"][UNIT],
                      encoding="utf-8")
    assert _job(manager, "probe", UNIT)["state"] == "passed"
    assert not ws.unit_view(UNIT)["mastered"] and "operator:" + UNIT not in ws.load_progress()["verified_files"]
    reopened = JobManager(LearningWorkspace(tmp_path), RunSession())
    assert reopened.get(job["job_id"])["result"] == job["result"]
    assert reopened.list_jobs(state="failed")[0]["result"]["diagnostics_total"] == 7


def test_lesson19_feedback_survives_restart_and_requires_actual_run(tmp_path):
    ws = LearningWorkspace(tmp_path)
    folder = ws.create_project(AUDIT)
    manager = JobManager(ws, RunSession())
    original = {}
    for kind in ("run", "check"):
        job = original[kind] = _job(manager, kind)
        assert job["state"] == "failed" and job["result"]["diagnostics_total"] == 4
        items = job["result"]["diagnostics"]
        assert [d["file"] for d in items] == ["task.json", "missing.txt", "duplicate.txt", "format.txt"]
        assert items[0]["field"] == "split" and items[0]["sha256"]
        assert items[2]["line"] == 2 and items[3]["line"] == 1
        if kind == "check":
            result = job["result"]
            report = Path(result["result_path"]) / result["exercise_report"]
            assert json.loads(report.read_text(encoding="utf-8"))["observations"]["diagnostics"] == items
    task = read(folder, "task.json")
    save(folder / "task.json", dict(task, split=exercises()[2]))
    (folder / "missing.txt").unlink()
    manager = JobManager(LearningWorkspace(tmp_path), RunSession())
    for kind in ("run", "check"):
        assert manager.get(original[kind]["job_id"])["result"] == original[kind]["result"]
        job = _job(manager, kind)
        assert job["state"] == "failed" and job["result"]["diagnostics_total"] == 3
        assert "Отсутствует missing.txt" in job["detail"]
    runpy.run_path(str(Path(__file__).with_name("learn_applied_solutions.py")))["fix"](folder)
    save(folder / "answer.json", {"occlusion": "Размечаю только видимые границы головки болта."})
    assert _job(manager, "check")["state"] == "failed"
    assert _job(manager, "run")["state"] == "passed" and not ws.unit_view(AUDIT)["mastered"]
    assert _job(manager, "check")["state"] == "passed"
    assert LearningWorkspace(tmp_path).unit_view(AUDIT)["mastered"]


def test_answer_fields_do_not_reveal_answers_or_unlock_review():
    with pytest.raises(diagnostics.Issues) as settings:
        config({"conf": True, "epochs": 0}, names=["bolt"])
    assert {item["field"] for item in settings.value.items} == {"imgsz", "epochs", "conf", "names"}
    report = dict(A=dict(totals=dict(fn=0, fp=0)), B=dict(totals=dict(fn=9857, fp=9688)))
    with pytest.raises(diagnostics.Issues) as caught:
        verify(COMPARE, report, {})
    assert [item["field"] for item in caught.value.items] == ["delta_fp", "delta_fn", "choice", "reason"]
    assert "9857" not in str(caught.value.items)
    with pytest.raises(ValueError, match="второй опыт"):
        verify(DEFEND, {}, {}, facts_only=True)
    with pytest.raises(diagnostics.Issues) as trial:
        trial_config({"factor": "unknown"}, {}, COMPARE)
    assert {item["field"] for item in trial.value.items} == {"hypothesis", "expected", "metric", "factor"}


@pytest.mark.parametrize("damage", ["absent", "attempt_id", "job_id", "unit_id", "malformed"])
def test_applied_channel_cannot_turn_invalid_response_or_cancel_into_success(tmp_path, damage):
    job = dict(job_id="job", attempt_id="attempt", unit_id=AUDIT)
    if damage != "absent":
        body = dict(job, diagnostics=[])
        if damage == "malformed":
            body["diagnostics"] = [{}]
        else:
            body[damage] = "changed"
        save(tmp_path / "response.json", body)
    status = {"log": "SUCCESS", "exit_code": 0}
    assert diagnostics.finish_run(job, status, "passed", str(tmp_path)) == "failed"
    assert not status["ok"] and status["diagnostics"][0]["hint"]
    assert diagnostics.finish_run(job, status, "cancelled", str(tmp_path)) == "cancelled"
    assert status["diagnostics"][0]["code"] == "cancelled" and status["not_checked"]


def test_legacy_examples_hidden_from_history_and_report_preview(tmp_path):
    ws = LearningWorkspace(tmp_path)
    service = LearningService(ws)
    root = ws.state_dir / "results" / "old"
    path = root / "learn-result.json"
    save(path, {"observations": {"message": "ожидалось SECRET", "diagnostics": [{"expected": "SECRET"}]}})
    legacy = dict(job_id="old", unit_id=UNIT, kind="check", state="failed", detail="ожидалось SECRET",
                  log="SECRET", result=dict(kind="code", detail="SECRET", result_path=str(root)))
    service.jobs._jobs["old"] = legacy
    assert "SECRET" not in str(service.jobs.get("old"))
    assert "SECRET" not in str(service.jobs.list_jobs())
    assert "SECRET" not in str(service._result_file("old", "learn-result.json"))
    assert "SECRET" in path.read_text(encoding="utf-8") and "SECRET" in legacy["detail"]
