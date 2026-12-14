"""Isolated subprocess runner for learn checks."""

from __future__ import annotations

import codecs
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from smartrain.services.learn import LEARN_CHECK_ENV, process_tree
from smartrain.services.learn.safe_paths import is_link_or_junction, manifest_glob


def copy_project(
    src: Path,
    destination: Path | None = None,
    *,
    clean_paths: list[str] | tuple[str, ...] = (),
    project_dirname: str = "project",
    include_patterns: list[str] | None = None,
) -> Path:
    if is_link_or_junction(Path(src)):
        raise ValueError(f"project root is a symbolic link or junction: {src}")
    src = Path(src).resolve()
    for root, dirs, files in os.walk(src, followlinks=False):
        for name in [*dirs, *files]:
            if is_link_or_junction(Path(root) / name):
                raise ValueError(f"project contains a symbolic link or junction: {Path(root) / name}")
    dst = Path(tempfile.mkdtemp(prefix="smartrain-learn-check-")) if destination is None else Path(destination)
    if destination is not None:
        dst.mkdir(parents=True, exist_ok=False)
    # Drop generated top-level outputs before copying, rather than copying and deleting gigabytes.
    excluded_roots = {str(relative).replace("\\", "/").split("/")[0] for relative in clean_paths
                      if "/" not in str(relative).replace("\\", "/").strip("/")}
    ignore = shutil.ignore_patterns(
        ".venv",
        "venv",
        "__pycache__",
        "*.pyc",
        ".smartrain-learn",
        ".git",
        # Attempts are siblings of the active project's files in older progress layouts.
        # They must not be copied into another attempt's verification snapshot.
        "attempts",
        *excluded_roots,
    )
    if project_dirname in {"", ".", ".."} or "/" in project_dirname or "\\" in project_dirname:
        raise ValueError(f"unsafe check copy folder name: {project_dirname!r}")
    if include_patterns is None:
        shutil.copytree(src, dst / project_dirname, ignore=ignore, dirs_exist_ok=True)
    else:
        project = dst / project_dirname
        project.mkdir(parents=True, exist_ok=True)
        for pattern in include_patterns:
            normalized = str(pattern).replace("\\", "/")
            if Path(normalized).is_absolute() or ".." in normalized.split("/"):
                raise ValueError(f"unsafe input pattern: {pattern}")
            for source in manifest_glob(src, normalized):
                if not source.is_file():
                    continue
                relative = source.relative_to(src)
                if relative.parts[0] == "runs" and "tests" in relative.parts:
                    continue
                if relative.parts[0] in excluded_roots:
                    continue
                destination_file = project / relative
                destination_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination_file)

    project = dst / project_dirname
    for clean_relative in clean_paths:
        normalized = str(clean_relative).replace("\\", "/")
        parts = normalized.split("/")
        if (not normalized or normalized.startswith("/") or ":" in parts[0]
                or any(part in {"", ".", ".."} for part in parts)):
            raise ValueError(f"unsafe generated path in learn manifest: {clean_relative}")
        target = project.joinpath(*parts)
        resolved = target.resolve(strict=False)
        if project.resolve() not in resolved.parents and resolved != project.resolve():
            raise ValueError(f"generated path escapes the verification project: {clean_relative}")
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    return project


def run_command(
    args: list[str],
    *,
    cwd: Path,
    timeout_sec: float,
    env_extra: dict[str, str] | None = None,
    cancel_event: Any | None = None,
    output_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env[LEARN_CHECK_ENV] = "1"
    if env_extra:
        env.update(env_extra)
    options: dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        options["start_new_session"] = True
    process: subprocess.Popen[bytes] | None = None
    output = {"stdout": "", "stderr": ""}
    truncated = {"stdout": False, "stderr": False}
    output_lock = threading.Lock()
    readers: list[threading.Thread] = []

    def drain(stream, key: str) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                chunk = stream.read1(8192)
                if not chunk:
                    break
                decoded = decoder.decode(chunk)
                if decoded:
                    with output_lock:
                        output[key] += decoded
                        if len(output[key]) > 1_000_000:
                            output[key] = output[key][-1_000_000:]
                            truncated[key] = True
                    if output_callback is not None:
                        try:
                            output_callback(key, decoded)
                        except Exception:  # noqa: BLE001 - display callbacks cannot fail execution
                            pass
            tail = decoder.decode(b"", final=True)
            if tail:
                with output_lock:
                    output[key] = (output[key] + tail)[-1_000_000:]
        except (OSError, ValueError):
            pass

    def finish_readers() -> None:
        for reader in readers:
            reader.join(timeout=3)

    try:
        process = subprocess.Popen(
            args,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=-1,
            env=env,
            **options,
        )
        process_tree.attach(process)
        assert process.stdout is not None and process.stderr is not None
        readers = [
            threading.Thread(target=drain, args=(process.stdout, "stdout"), daemon=True),
            threading.Thread(target=drain, args=(process.stderr, "stderr"), daemon=True),
        ]
        for reader in readers:
            reader.start()
        deadline = time.monotonic() + timeout_sec
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _kill_process_tree(process)
                finish_readers()
                return {"ok": False, "exit_code": process.returncode, **output, "log_truncated": truncated,
                        "timeout": False, "cancelled": True, "error": "cancelled"}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_tree(process)
                finish_readers()
                return {"ok": False, "exit_code": 3, **output, "log_truncated": truncated,
                        "timeout": True, "cancelled": False, "error": f"timeout after {timeout_sec}s"}
            code = process.poll()
            if code is not None:
                break
            time.sleep(min(remaining, 0.05 if cancel_event is not None else 0.1))
        process_tree.close_descendants(process)
        finish_readers()
        return {
            "ok": code == 0,
            "exit_code": code,
            **output,
            "log_truncated": truncated,
            "timeout": False,
            "cancelled": False,
            "error": None,
        }
    except OSError as exc:
        return {"ok": False, "exit_code": 2, **output, "stderr": str(exc), "timeout": False,
                "cancelled": False, "error": str(exc)}


def _kill_process_tree(process: subprocess.Popen[Any]) -> None:
    process_tree.stop(process)


def run_python_script(
    script: Path,
    *,
    cwd: Path,
    timeout_sec: float,
    env_extra: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    cancel_event: Any | None = None,
    output_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    args = [sys.executable, str(script)]
    if extra_args:
        args.extend(extra_args)
    return run_command(args, cwd=cwd, timeout_sec=timeout_sec, env_extra=env_extra,
                       cancel_event=cancel_event, output_callback=output_callback)


def cleanup_dir(path: Path) -> None:
    try:
        shutil.rmtree(path if path.name != "project" else path.parent, ignore_errors=True)
    except OSError:
        pass
