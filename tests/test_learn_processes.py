from __future__ import annotations

import os
import sys
import time

import pytest

from smartrain.services.learn.run_session import RunSession

pytestmark = pytest.mark.learn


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
        try:
            os.kill(child_pid, 0)
        except OSError:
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
