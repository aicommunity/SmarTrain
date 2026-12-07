"""Isolated subprocess runner for learn checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from smartrain.services.learn import LEARN_CHECK_ENV


def copy_project(src: Path) -> Path:
    dst = Path(tempfile.mkdtemp(prefix="smartrain-learn-check-"))
    ignore = shutil.ignore_patterns(
        ".venv",
        "venv",
        "__pycache__",
        "*.pyc",
        ".smartrain-learn",
        ".git",
    )
    shutil.copytree(src, dst / "project", ignore=ignore, dirs_exist_ok=True)
    return dst / "project"


def run_command(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env[LEARN_CHECK_ENV] = "1"
    if env_extra:
        env.update(env_extra)
    try:
        completed = subprocess.run(
            args,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        return {
            "ok": completed.returncode == 0,
            "exit_code": completed.returncode,
            "stdout": completed.stdout or "",
            "stderr": completed.stderr or "",
            "timeout": False,
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "ok": False,
            "exit_code": 3,
            "stdout": stdout,
            "stderr": stderr,
            "timeout": True,
            "error": f"timeout after {timeout_sec}s",
        }
    except OSError as exc:
        return {
            "ok": False,
            "exit_code": 2,
            "stdout": "",
            "stderr": str(exc),
            "timeout": False,
            "error": str(exc),
        }


def run_python_script(
    script: Path,
    *,
    cwd: Path,
    timeout_sec: float,
    env_extra: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    args = [sys.executable, str(script)]
    if extra_args:
        args.extend(extra_args)
    return run_command(args, cwd=cwd, timeout_sec=timeout_sec, env_extra=env_extra)


def cleanup_dir(path: Path) -> None:
    try:
        shutil.rmtree(path if path.name != "project" else path.parent, ignore_errors=True)
    except OSError:
        pass
