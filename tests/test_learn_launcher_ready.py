from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest


@pytest.mark.learn
def test_launcher_ready_binds_ephemeral_port_and_shutdown_is_authenticated(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    learn_root = tmp_path / "Learn workspace"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.Popen(
        [sys.executable, "-E", "-s", "-m", "smartrain", "learn", "ui", "--root", str(learn_root),
         "--bind", "127.0.0.1", "--port", "0", "--no-browser", "--launcher-ready"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def collect_stdout() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip("\r\n"))
        lines.put(None)

    threading.Thread(target=collect_stdout, daemon=True).start()
    try:
        first = lines.get(timeout=20)
        assert first is not None and first.startswith("SMARTRAIN_LEARN_READY\t")
        payload = json.loads(first.split("\t", 1)[1])
        assert payload["protocol"] == 1
        assert isinstance(payload["pid"], int) and payload["pid"] > 0
        # Windows python.exe is a console launcher that can hand execution to a
        # child interpreter, so the HTTP process PID need not equal Popen.pid.
        if os.name != "nt":
            assert payload["pid"] == process.pid
        assert payload["instance_id"]
        assert payload["token"]

        url = payload["url"]
        status_request = urllib.request.Request(url + "api/status", headers={"X-ST-Token": payload["token"]})
        status = json.loads(urllib.request.urlopen(status_request, timeout=3).read())
        assert status["instance_id"] == payload["instance_id"]

        origin = url.rstrip("/")
        request = urllib.request.Request(
            url + "api/session/shutdown",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": origin, "X-ST-Token": payload["token"]},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            assert response.status == 202
        assert process.wait(timeout=10) == 0
        assert lines.get(timeout=2) is None
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

