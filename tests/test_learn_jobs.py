from __future__ import annotations

import time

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
    started = manager.start("check", unit["id"], "operator", task_id=unit["task_id"])

    deadline = time.monotonic() + 2
    result = manager.get(started["job_id"])
    while result["state"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.01)
        result = manager.get(started["job_id"])

    assert result["state"] == "passed"
    assert received["job_id"] == started["job_id"]
    assert result["result"]["job_id"] == started["job_id"]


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
