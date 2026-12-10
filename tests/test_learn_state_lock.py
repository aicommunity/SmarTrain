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
