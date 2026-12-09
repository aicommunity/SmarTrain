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
