from __future__ import annotations

import sys
import time

import psutil
import pytest

from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.runner import copy_project

pytestmark = pytest.mark.learn


def test_check_copy_cleans_only_declared_outputs_and_skips_other_attempts(tmp_path) -> None:
    source = tmp_path / "attempt-1"
    (source / "runs" / "detect" / "old").mkdir(parents=True)
    (source / "attempts" / "attempt-2").mkdir(parents=True)
    (source / "datasets" / "input").mkdir(parents=True)
    (source / "train.py").write_text("print('train')", encoding="utf-8")
    (source / "runs" / "detect" / "old" / "best.pt").write_bytes(b"old checkpoint")
    (source / "attempts" / "attempt-2" / "train.py").write_text("other attempt", encoding="utf-8")
    (source / "datasets" / "input" / "frame.jpg").write_bytes(b"input")

    checked = copy_project(source, tmp_path / "check", clean_paths=["runs"])

    assert (checked / "train.py").is_file()
    assert (checked / "datasets" / "input" / "frame.jpg").is_file()
    assert not (checked / "runs").exists()
    assert not (checked / "attempts").exists()
    assert (source / "runs" / "detect" / "old" / "best.pt").read_bytes() == b"old checkpoint"
    assert (source / "attempts" / "attempt-2" / "train.py").is_file()


def wait_for_exit(session: RunSession, timeout: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = session.status()
        if not status["running"]:
            return status
        time.sleep(0.03)
    pytest.fail("process did not finish in time")


def test_run_session_streams_early_output_accepts_stdin_and_reports_exit(tmp_path) -> None:
    session = RunSession()
    code = "import sys; print('READY', flush=True); value=input(); print('GOT:'+value, flush=True)"
    session.start_argv([sys.executable, "-u", "-c", code], tmp_path)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and "READY" not in session.status()["log"]:
        time.sleep(0.02)
    assert session.status()["running"] is True
    assert "READY" in session.status()["log"]
    session.send_input("hello")
    result = wait_for_exit(session)
    assert result["outcome"] == "success"
    assert result["exit_code"] == 0
    assert "GOT:hello" in result["log"]

    session.start_argv([sys.executable, "-c", "raise SystemExit(7)"], tmp_path)
    failed = wait_for_exit(session)
    assert failed["outcome"] == "error"
    assert failed["exit_code"] == 7


def test_run_session_refuses_second_process_and_stops_child_tree(tmp_path) -> None:
    session = RunSession()
    child_code = "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); print(p.pid, flush=True); time.sleep(30)"
    session.start_argv([sys.executable, "-u", "-c", child_code], tmp_path)
    deadline = time.monotonic() + 5
    child_pid = None
    while time.monotonic() < deadline:
        output = session.status()["log"].strip()
        if output.isdigit():
            child_pid = int(output)
            break
        time.sleep(0.03)
    assert child_pid is not None
    with pytest.raises(RuntimeError, match="ещё выполняется"):
        session.start_argv([sys.executable, "-c", "pass"], tmp_path)
    stopped = session.stop()
    assert stopped["running"] is False
    assert stopped["outcome"] == "stopped"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        # Windows CPython 3.10 can raise SystemError for os.kill(dead_pid, 0).
        if not psutil.pid_exists(child_pid):
            break
        time.sleep(0.05)
    else:
        pytest.fail("child process is still alive after stopping the process tree")


def test_run_session_bounds_the_captured_log_and_can_start_again(tmp_path) -> None:
    session = RunSession()
    session.start_argv([sys.executable, "-c", "print('x' * 1100000)"], tmp_path)
    completed = wait_for_exit(session, timeout=10)
    assert completed["outcome"] == "success"
    assert completed["log_truncated"] is True
    assert len(completed["log"]) <= 20_000
    session.start_argv([sys.executable, "-c", "print('RESTARTED')"], tmp_path)
    restarted = wait_for_exit(session)
    assert restarted["outcome"] == "success"
    assert "RESTARTED" in restarted["log"]


def test_session_enforces_run_timeout(tmp_path):
    session = RunSession()
    session.start_argv([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, timeout_sec=0.2)
    until = time.monotonic() + 5
    while session.status()["running"] and time.monotonic() < until:
        time.sleep(0.02)
    assert session.status()["outcome"] == "timeout"
    assert not session.status()["running"]


def test_runner_closes_descendants_after_parent_exits(tmp_path):
    import psutil

    from smartrain.services.learn.runner import run_command

    child_pid = tmp_path / "child.pid"
    code = ("import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
            f"open({str(child_pid)!r},'w').write(str(p.pid)); time.sleep(.2)")
    result = run_command([sys.executable, "-c", code], cwd=tmp_path, timeout_sec=5)
    assert result["ok"]
    pid = int(child_pid.read_text())
    until = time.monotonic() + 3
    while psutil.pid_exists(pid) and time.monotonic() < until:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return
        except psutil.NoSuchProcess:
            return
        time.sleep(.02)
    assert not psutil.pid_exists(pid)
