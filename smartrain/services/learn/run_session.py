"""One-process-at-a-time runner used by the local learn UI.

The session lifecycle follows the VirtualComputer local learning runner; see
THIRD_PARTY_NOTICES.md for source attribution and license.
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


class RunSession:
    MAX_LOG_CHARS = 1_000_000

    def __init__(self, status_path: Path | None = None) -> None:
        self.status_path = status_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._log = ""
        self._lock = threading.RLock()
        self._outcome = "idle"
        self._script: str | None = None
        self._truncated = False
        self._started_at: float | None = None

    def start(self, script: Path, cwd: Path, *, args: list[str] | None = None,
              env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        return self.start_argv([sys.executable, str(script), *(args or [])], cwd, env_extra=env_extra)

    def start_argv(self, argv: list[str], cwd: Path, *, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Предыдущее задание ещё выполняется")
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            if env_extra:
                env.update(env_extra)
            options: dict[str, Any] = {}
            if os.name == "nt":
                options["creationflags"] = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                                             | getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                options["start_new_session"] = True
            try:
                proc = subprocess.Popen(
                    argv, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, bufsize=0, env=env, **options,
                )
            except OSError as exc:
                self._outcome = "error"
                self._script = " ".join(argv)
                self._append(f"Не удалось запустить процесс: {exc}\n")
                return self.status()
            self._proc = proc
            self._log = ""
            self._truncated = False
            self._outcome = "running"
            self._script = " ".join(argv)
            self._started_at = time.time()
        threading.Thread(target=self._pump, args=(proc,), daemon=True, name=f"learn-run-{proc.pid}").start()
        return self.status()

    @staticmethod
    def _collapse_overwrites(text: str) -> str:
        """Keep only the final state of lines redrawn with a bare carriage return (progress bars)."""
        lines = text.split("\n")
        for index, line in enumerate(lines):
            body = line[:-1] if line.endswith("\r") else line
            if "\r" in body:
                parts = [part for part in line.split("\r") if part]
                lines[index] = parts[-1] if parts else ""
        return "\n".join(lines)

    def _append(self, text: str) -> None:
        with self._lock:
            # Re-collapse from the start of the current (unfinished) line so progress updates
            # overwrite each other instead of pushing useful output out of the log window.
            start = self._log.rfind("\n") + 1
            self._log = self._log[:start] + self._collapse_overwrites(self._log[start:] + text)
            if len(self._log) > self.MAX_LOG_CHARS:
                self._log = self._log[-self.MAX_LOG_CHARS:]
                self._truncated = True

    def _pump(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                self._append(decoder.decode(chunk))
            self._append(decoder.decode(b"", final=True))
        except (OSError, ValueError) as exc:
            self._append(f"\nОшибка чтения вывода: {exc}\n")
        code = proc.wait()
        with self._lock:
            # Only the process that owns this reader may update this session's terminal state.
            if self._proc is proc and self._outcome == "running":
                self._outcome = "success" if code == 0 else "error"

    def send_input(self, value: str) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise RuntimeError("Нет запущенного процесса, ожидающего ввод")
            try:
                proc.stdin.write((value + "\n").encode("utf-8"))
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Не удалось передать ввод: {exc}") from exc
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return self.status()
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=5, check=False)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        with self._lock:
            if self._proc is proc:
                self._outcome = "stopped"
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            running = proc is not None and proc.poll() is None
            return {
                "running": running,
                "outcome": "running" if running else self._outcome,
                "script": self._script,
                "pid": proc.pid if proc is not None else None,
                "exit_code": proc.poll() if proc is not None and not running else None,
                "log": self._log[-20000:],
                "log_truncated": self._truncated or len(self._log) > 20000,
                "started_at": self._started_at,
                "ts": time.time(),
            }
