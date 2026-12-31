import json

import pytest

from smartrain.services.learn import replays
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.storage import cleanup_replays, cleanup_results, storage_status
from smartrain.services.learn.workspace import LearningError, LearningWorkspace


def test_cleanup_previews_owned_outputs_and_preserves_receipt_and_source(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    source = workspace.create_project("st_01_workspace") / "README.md"
    before = source.read_bytes()
    manager = JobManager(workspace, RunSession())
    result = workspace.state_dir / "results" / "job-a" / "p"
    result.mkdir(parents=True)
    (result / "large.log").write_bytes(b"output")
    manager._write({"job_id": "job-a", "state": "failed", "result": {"result_path": str(result)}})
    plan = cleanup_results(workspace, manager, ["job-a"])
    assert plan["bytes"] == 6
    assert result.exists()
    with pytest.raises(LearningError):
        cleanup_results(workspace, manager, ["job-a"], dry_run=False)
    (result / "extra").write_bytes(b"added")
    with pytest.raises(LearningError) as err:
        cleanup_results(workspace, manager, ["job-a"], dry_run=False, fingerprint=plan["fingerprint"])
    assert err.value.status == 409
    stamp = cleanup_results(workspace, manager, ["job-a"])["fingerprint"]
    cleanup_results(workspace, manager, ["job-a"], dry_run=False, fingerprint=stamp)
    with pytest.raises(LearningError):
        cleanup_results(workspace, manager, ["job-a"], dry_run=False, fingerprint=stamp)
    assert not result.exists()
    assert manager.get("job-a")["artifacts_removed_at"]
    assert source.read_bytes() == before


def test_cleanup_rejects_source_paths_and_verified_results(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    manager = JobManager(workspace, RunSession())
    source = workspace.create_project("st_01_workspace")
    manager._write({"job_id": "unsafe", "state": "passed", "result": {"result_path": str(source)}})
    with pytest.raises(LearningError):
        cleanup_results(workspace, manager, ["unsafe"], dry_run=False)
    progress = workspace.load_progress()
    progress["verified_files"]["operator:st_01_workspace"] = {"result_id": "unsafe"}
    workspace.save_progress(progress)
    with pytest.raises(LearningError, match="используется"):
        cleanup_results(workspace, manager, ["unsafe"])


def test_job_index_keeps_one_thousand_logs_out_of_memory(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    manager = JobManager(workspace, RunSession())
    for i in range(1000):
        manager._write({"job_id": f"job-{i}", "state": "failed", "created_at": i, "log": "x" * 10000,
                        "metric_summaries": [{"run_id": "run", "parameters": {"large_manifest": "y" * 10000}}]})
    restarted = JobManager(workspace, RunSession())
    assert len(restarted._jobs) == 1000
    assert all("log" not in item for item in restarted._jobs.values())
    assert all("parameters" not in item["metric_summaries"][0] for item in restarted._jobs.values())
    assert len(restarted.get("job-999")["metric_summaries"][0]["parameters"]["large_manifest"]) == 10000
    assert len(restarted.get("job-999")["log"]) == 10000
    assert restarted.list_jobs(limit=1, offset=1)[0]["job_id"] == "job-998"
    assert "log" in json.loads((workspace.state_dir / "jobs/job-999.json").read_text())


def test_cleanup_replays_previews_verifies_fingerprint_and_preserves_credit(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("st_01_workspace", "operator")
    checked = workspace.run_check(unit_id="st_01_workspace", track="operator", device="cpu")
    assert checked["ok"]
    before_progress = workspace.progress_path.read_bytes()
    rid = replays.manage(workspace, {
        "id": "st_01_workspace", "track": "operator", "phase": "practice",
        "attempt_id": checked["attempt_id"], "mode": "starter",
    })["replay_id"]
    replay_dir = workspace.state_dir / "r" / rid
    assert replay_dir.is_dir()

    manager = JobManager(workspace, RunSession())
    assert storage_status(workspace, manager)["replays_bytes"] > 0

    plan = cleanup_replays(workspace, manager)
    assert plan["dry_run"] is True
    assert len(plan["files"]) == 1
    assert plan["files"][0]["replay_id"] == rid
    assert plan["bytes"] > 0
    assert replay_dir.is_dir()

    with pytest.raises(LearningError):
        cleanup_replays(workspace, manager, dry_run=False)
    (replay_dir / "p" / "extra.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(LearningError) as exc:
        cleanup_replays(workspace, manager, dry_run=False, fingerprint=plan["fingerprint"])
    assert exc.value.status == 409

    fresh = cleanup_replays(workspace, manager)
    result = cleanup_replays(workspace, manager, dry_run=False, fingerprint=fresh["fingerprint"])
    assert result["dry_run"] is False
    assert result["remaining"] == []
    assert len(result["files"]) == 1
    assert not replay_dir.exists()
    assert list((workspace.state_dir / "r").glob("*.json")) == []
    assert workspace.progress_path.read_bytes() == before_progress
    assert storage_status(workspace, manager)["replays_bytes"] == 0
