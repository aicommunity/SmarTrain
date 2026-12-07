"""Background run session for learn UI."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


class RunSession:
    def __init__(self, status_path: Path | None = None) -> None:
        self.status_path = status_path
        self._proc: subprocess.Popen[str] | None = None
        self._log = ""
        self._lock = threading.Lock()
        self._outcome = "idle"
        self._script: str | None = None

    def start(self, script: Path, cwd: Path, *, args: list[str] | None = None, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        self.stop()
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        if env_extra:
            env.update(env_extra)
        cmd = [sys.executable, str(script), *(args or [])]
        self._log = ""
        self._outcome = "running"
        self._script = str(script)
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return self.status()

    def start_argv(self, argv: list[str], cwd: Path, *, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        self.stop()
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        if env_extra:
            env.update(env_extra)
        self._log = ""
        self._outcome = "running"
        self._script = " ".join(argv)
        self._proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return self.status()

    def _pump(self) -> None:
        assert self._proc is not None
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            with self._lock:
                self._log += line
                if len(self._log) > 1_000_000:
                    self._log = self._log[-1_000_000:]
        code = self._proc.wait()
        with self._lock:
            self._outcome = "success" if code == 0 else "error"

    def stop(self) -> dict[str, Any]:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            with self._lock:
                self._outcome = "stopped"
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "running": running,
                "outcome": "running" if running else self._outcome,
                "script": self._script,
                "log": self._log[-20000:],
                "ts": time.time(),
            }
