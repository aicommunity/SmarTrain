import json

import pytest

from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.storage import cleanup_results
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
