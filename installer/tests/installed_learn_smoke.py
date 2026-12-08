"""Exercise the Learn launcher-ready HTTP protocol from an installed runtime."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path


def _reader(stream, target: queue.Queue[str | None]) -> None:
    try:
        target.put(stream.readline())
    except Exception:
        target.put(None)


def _request(url: str, *, token: str | None = None, origin: str | None = None,
             data: bytes | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if token:
        request.add_header("X-ST-Token", token)
    if origin:
        request.add_header("Origin", origin)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--runtime-manifest", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    python = args.python.resolve()
    root = args.root.resolve()
    manifest = args.runtime_manifest.resolve()
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("PYTHON"):
            env.pop(name, None)
    env.update({
        "SMARTRAIN_RUNTIME_MANIFEST": str(manifest),
        "YOLO_CONFIG_DIR": str(Path(env.get("LOCALAPPDATA", root)) / "SmarTrain" / "ultralytics"),
        "YOLO_AUTOINSTALL": "False",
        "PYTHONIOENCODING": "utf-8",
    })
    command = [str(python), "-E", "-s", "-m", "smartrain", "learn", "ui",
               "--root", str(root), "--bind", "127.0.0.1", "--port", "0",
               "--no-browser", "--launcher-ready"]
    process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    ready_lines: queue.Queue[str | None] = queue.Queue()
    stderr_lines: list[str] = []
    threading.Thread(target=_reader, args=(process.stdout, ready_lines), daemon=True).start()

    def read_stderr() -> None:
        assert process.stderr is not None
        stderr_lines.extend(process.stderr.readlines())

    threading.Thread(target=read_stderr, daemon=True).start()
    report: dict[str, object] = {"protocol": "launcher-ready-v1", "command": command}
    try:
        line = ready_lines.get(timeout=60)
        if not line or not line.startswith("SMARTRAIN_LEARN_READY\t"):
            raise RuntimeError(f"Expected a clean readiness line, got: {line!r}; stderr: {''.join(stderr_lines)}")
        ready = json.loads(line.split("\t", 1)[1])
        if ready.get("protocol") != 1 or not ready.get("token") or not ready.get("instance_id"):
            raise RuntimeError("Readiness response is missing protocol, token or instance ID")
        url = str(ready["url"])
        status, page = _request(url)
        if status != 200 or b"SmarTrain" not in page:
            raise RuntimeError(f"Learn page returned HTTP {status}")
        origin = url.rstrip("/")
        status, body = _request(url.rstrip("/") + "/api/session/shutdown",
                                token=str(ready["token"]), origin=origin, data=b"{}")
        if status != 202:
            raise RuntimeError(f"Authenticated shutdown returned HTTP {status}: {body[:200]!r}")
        code = process.wait(timeout=15)
        if code != 0:
            raise RuntimeError(f"Learn server exited with code {code}; stderr: {''.join(stderr_lines)}")
        report.update({"ok": True, "http_status": 200, "shutdown_status": status,
                       "instance_id": ready["instance_id"], "pid": ready["pid"],
                       "token_redacted": True})
    except Exception as error:
        report.update({"ok": False, "error": str(error), "stderr": "".join(stderr_lines)[-4000:]})
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
