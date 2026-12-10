from __future__ import annotations

import os
import subprocess
import sys

from smartrain.services.learn.progress import default_progress, load_progress, save_progress
from smartrain.services.learn.state_lock import StateLock


def test_progress_transactions_survive_concurrent_processes(tmp_path):
    path = tmp_path / "progress.json"
    save_progress(path, default_progress())
    script = """
import sys
from pathlib import Path
from smartrain.services.learn.progress import load_progress,save_progress
from smartrain.services.learn.state_lock import StateLock
p=Path(sys.argv[1])
for _ in range(20):
    with StateLock(p.with_name('progress.lock')):
        data=load_progress(p)
        data['transaction_count']=data.get('transaction_count',0)+1
        save_progress(p,data)
"""
    children = [subprocess.Popen([sys.executable, "-c", script, str(path)], env=os.environ.copy())
                for _ in range(3)]
    try:
        assert [child.wait(timeout=30) for child in children] == [0, 0, 0]
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()
    assert load_progress(path)["transaction_count"] == 60
    assert not list(tmp_path.glob(".progress-*.tmp"))


def test_state_lock_is_reentrant_across_workspace_instances(tmp_path):
    with StateLock(tmp_path / "progress.lock"):
        with StateLock(tmp_path / "progress.lock", timeout=0):
            pass


def test_concurrent_attempt_creation_allocates_distinct_numbers_and_folders(tmp_path):
    from smartrain.services.learn.workspace import LearningWorkspace

    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("st_01_workspace")
    script = """
import sys
from pathlib import Path
from smartrain.services.learn.workspace import LearningWorkspace
LearningWorkspace(Path(sys.argv[1])).new_attempt('st_01_workspace')
"""
    children = [subprocess.Popen([sys.executable, "-c", script, str(workspace.root)]) for _ in range(3)]
    try:
        assert [child.wait(timeout=30) for child in children] == [0, 0, 0]
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()
    attempts = workspace.load_progress()["attempts"]["operator:st_01_workspace"]
    assert len(attempts) == 4
    assert len({attempt["id"] for attempt in attempts}) == 4
    assert len({attempt["path"] for attempt in attempts}) == 4
    from pathlib import Path
    assert all((Path(attempt["path"]) / "README.md").is_file() for attempt in attempts)


def test_new_attempt_rejects_an_execution_owned_by_another_manager(tmp_path):
    import pytest

    from smartrain.services.learn.jobs import JobManager, WorkspaceJobLease
    from smartrain.services.learn.run_session import RunSession
    from smartrain.services.learn.workspace import LearningError, LearningWorkspace

    workspace = LearningWorkspace(tmp_path / "learn")
    manager = JobManager(workspace, RunSession())
    with WorkspaceJobLease(workspace, "foreign-job"):
        with pytest.raises(LearningError) as error:
            manager.new_attempt("st_01_workspace")
    assert error.value.status == 409 and error.value.code == "job_busy"
