from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from smartrain.services.learn.jobs import JobManager, WorkspaceJobLease
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn


def test_workspace_execution_lease_is_exclusive_and_released(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    first = WorkspaceJobLease(workspace, "first")
    second = WorkspaceJobLease(workspace, "second")
    first.acquire()
    try:
        with pytest.raises(LearningError, match="уже выполняется"):
            second.acquire()
    finally:
        first.release()
    second.acquire()
    second.release()


def test_job_manager_passes_its_job_id_to_the_check_result(tmp_path, monkeypatch) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    unit = workspace.unit_view("ml_01_neural_networks", "operator")
    received = {}

    def fake_run_check(_task_id, **kwargs):
        received.update(kwargs)
        return {"ok": True, "status": 0, "skipped": False, "detail": "ok",
                "job_id": kwargs["job_id"], "result_path": str(workspace.state_dir / "results" / kwargs["job_id"])}

    monkeypatch.setattr(workspace, "run_check", fake_run_check)
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))
    answers = {q["id"]: q["options"][0]["id"] for q in unit["quiz_questions"]}
    started = manager.start("check", unit["id"], "operator", task_id=unit["task_id"], answers=answers)

    deadline = time.monotonic() + 2
    result = manager.get(started["job_id"])
    while result["state"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        result = manager.get(started["job_id"])

    assert result["state"] == "passed"
    assert received["job_id"] == started["job_id"]
    assert result["result"]["job_id"] == started["job_id"]


def test_job_manager_streams_and_persists_check_output_while_running(tmp_path, monkeypatch) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    unit = workspace.unit_view("ml_01_neural_networks", "operator")
    output_seen, finish_check = threading.Event(), threading.Event()

    def fake_run_check(_task_id, **kwargs):
        kwargs["output_callback"]("stdout", "Идёт проверка этапа 1\n")
        output_seen.set()
        assert finish_check.wait(timeout=3)
        return {"ok": True, "status": 0, "skipped": False, "detail": "Проверка пройдена.",
                "job_id": kwargs["job_id"]}

    monkeypatch.setattr(workspace, "run_check", fake_run_check)
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))
    answers = {q["id"]: q["options"][0]["id"] for q in unit["quiz_questions"]}
    started = manager.start("check", unit["id"], "operator", task_id=unit["task_id"], answers=answers)

    try:
        assert output_seen.wait(timeout=2)
        active = manager.get(started["job_id"])
        persisted = json.loads((workspace.state_dir / "jobs" / f"{started['job_id']}.json").read_text(encoding="utf-8"))
        assert active["state"] == "running"
        assert "Идёт проверка этапа 1" in active["log"]
        assert "Идёт проверка этапа 1" in persisted["log"]
    finally:
        finish_check.set()

    deadline = time.monotonic() + 2
    result = manager.get(started["job_id"])
    while result["state"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        result = manager.get(started["job_id"])
    assert result["state"] == "passed"
    assert "Идёт проверка этапа 1" in result["log"]


def test_job_manager_restores_completed_history_and_filters_by_context(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    first = JobManager(workspace, RunSession(workspace.state_dir / "first.json"))
    record = {
        "job_id": "b" * 32, "kind": "check", "unit_id": "ult_03_val", "track": "operator",
        "attempt_id": "operator:ult_03_val:attempt-1", "state": "passed", "created_at": 10,
        "result": {"ok": True},
    }
    first._write(record)

    restarted = JobManager(workspace, RunSession(workspace.state_dir / "second.json"))

    assert restarted.latest(unit_id="ult_03_val", track="operator", state="passed") == record
    assert restarted.latest(unit_id="ult_04_predict", track="operator") is None
    assert restarted.list_jobs(track="operator", attempt_id=record["attempt_id"]) == [record]


def test_job_manager_rejects_path_like_job_ids(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))

    with pytest.raises(LearningError, match="идентификатор задания"):
        manager.get("..\\outside")


def test_job_manager_marks_interrupted_jobs_as_terminal_history(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    first = JobManager(workspace, RunSession(workspace.state_dir / "first.json"))
    record = {"job_id": "c" * 32, "kind": "run", "unit_id": "ult_02_train", "track": "operator",
              "state": "running", "created_at": 10, "result": None}
    first._write(record)

    restarted = JobManager(workspace, RunSession(workspace.state_dir / "second.json"))

    restored = restarted.latest(unit_id="ult_02_train", track="operator")
    assert restored["state"] == "error"
    assert "перезапустился" in restored["detail"]


def test_job_manager_rejects_attempt_switch_during_active_job(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("st_02_scan", "operator")
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))
    manager._active = "busy-job"
    manager._jobs["busy-job"] = {"job_id": "busy-job", "state": "running"}

    with pytest.raises(LearningError, match="пока выполняется"):
        manager.activate_attempt("st_02_scan", "operator", "operator:st_02_scan:attempt-1")


def test_job_manager_persists_metric_summary_for_successful_result(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("ult_02_train", "operator")
    attempt_id = workspace.load_progress()["active_attempts"]["operator:ult_02_train"]
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))
    result_path = workspace.state_dir / "results" / "metric-job" / "project"
    run = result_path / "runs" / "detect" / "learn_train"
    run.mkdir(parents=True)
    (run / "results.csv").write_text(
        "epoch,metrics/mAP50(B)\n1,0.65\n", encoding="utf-8",
    )
    (run / "args.yaml").write_text("imgsz: 96\nepochs: 1\n", encoding="utf-8")
    job = {
        "job_id": "metric-job", "kind": "run", "unit_id": "ult_02_train", "track": "operator",
        "attempt_id": attempt_id, "unit_version": workspace.get_unit("ult_02_train")["version"],
        "data_fingerprint": "dataset-hash", "state": "passed", "created_at": 10,
        "result": {"result_path": str(result_path)},
    }
    manager._jobs[job["job_id"]] = job

    manager._record_metric_summaries(job)

    assert job["metric_summaries"][0]["metrics"]["metrics/mAP50(B)"]["value"] == 0.65
    assert job["metrics_comparison"]["status"] == "unavailable"
    assert "предыдущего успешного запуска" in job["metrics_comparison"]["reason"]


def test_yolo_info_demo_is_fixed_cancelable_and_does_not_change_progress(tmp_path, monkeypatch) -> None:
    from smartrain.services.learn.demo_worker import RESULT_MARKER

    workspace = LearningWorkspace(tmp_path / "learn")
    before = workspace.load_progress()
    unit = workspace.get_unit("yolo_01_overview")
    monkeypatch.setattr(workspace, "available_demos", lambda _unit: [{"id": "yolo_info", "ready": True}])
    report = {
        "schema_version": 1, "demo_id": "yolo_info", "model": "yolo11n.pt", "task": "detect",
        "class_count": 80, "names": {str(index): f"class_{index}" for index in range(80)},
        "source_checkpoint": "yolo11n.pt", "helmet_in_classes": False, "layers": 23, "parameters": 2_624_000,
    }

    class FakeRunSession:
        def start_argv(self, argv, _cwd, *, env_extra=None, timeout_sec=1800):
            self.argv = argv

        def status(self):
            return {"running": False, "outcome": "success", "exit_code": 0,
                    "log": RESULT_MARKER + json.dumps(report), "log_truncated": False}

        def stop(self):
            return {"running": False}

    manager = JobManager(workspace, FakeRunSession())
    with pytest.raises(LearningError, match="не зарегистрирована"):
        manager.start("demo", unit["id"], "operator", demo_id="arbitrary-command")
    started = manager.start("demo", unit["id"], "operator", demo_id="yolo_info")

    deadline = time.monotonic() + 2
    result = manager.get(started["job_id"])
    while result["state"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        result = manager.get(started["job_id"])

    after = workspace.load_progress()
    assert result["state"] == "passed"
    assert result["result"]["report"]["class_count"] == 80
    assert (Path(result["result"]["result_path"]) / "demo_report.json").is_file()
    assert Path(result["result"]["result_path"]).parent.name == started["job_id"][:8]
    assert after["tracks"]["operator"]["completed"] == before["tracks"]["operator"]["completed"]
    assert after["tracks"]["operator"]["mastered"] == before["tracks"]["operator"]["mastered"]


def test_yolo_info_demo_cancel_stops_worker_process_tree(tmp_path, monkeypatch) -> None:
    import threading

    workspace = LearningWorkspace(tmp_path / "learn")
    monkeypatch.setattr(workspace, "available_demos", lambda _unit: [{"id": "yolo_info", "ready": True}])
    stopped = threading.Event()
    launched = threading.Event()

    class CancellableRunSession:
        def start_argv(self, *_args, **_kwargs):
            launched.set()

        def status(self):
            return {"running": not stopped.is_set(), "outcome": "stopped" if stopped.is_set() else "running",
                    "exit_code": -1 if stopped.is_set() else None, "log": "", "log_truncated": False}

        def stop(self):
            stopped.set()
            return {"running": False}

    manager = JobManager(workspace, CancellableRunSession())
    started = manager.start("demo", "yolo_01_overview", "operator", demo_id="yolo_info")
    assert launched.wait(timeout=2)
    cancelled = manager.cancel(started["job_id"])

    deadline = time.monotonic() + 2
    result = manager.get(started["job_id"])
    while result["state"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        result = manager.get(started["job_id"])

    assert stopped.is_set()
    assert cancelled["job_id"] == started["job_id"]
    assert result["state"] == "cancelled"


def test_first_quiz_check_does_not_load_pytorch(tmp_path):
    """Loading PyTorch takes many seconds on a slow computer, and comparing answers does not need it."""
    import subprocess
    import sys

    code = """
import sys, time
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningWorkspace
ws = LearningWorkspace(sys.argv[1])
unit = ws.unit_view("ml_01_neural_networks", "operator")
manager = JobManager(ws, RunSession())
answers = {q["id"]: q["options"][0]["id"] for q in unit["quiz_questions"]}
job = manager.start("check", unit["id"], "operator", answers=answers)
while job["state"] in ("queued", "running"):
    time.sleep(.02)
    job = manager.get(job["job_id"])
assert job["result"]["kind"] == "quiz", job
assert "torch" not in sys.modules
"""
    env = {k: v for k, v in __import__("os").environ.items() if k != "SMART_TRAIN_LEARN_DEVICE"}
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "learn")], env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert done.returncode == 0, done.stderr
