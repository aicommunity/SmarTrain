"""Local offline learning helper (stdlib HTTP)."""

from __future__ import annotations

import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from smartrain.services.learn.resources import ui_resource
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningError, LearningWorkspace


class LearningService:
    def __init__(self, workspace: LearningWorkspace) -> None:
        self.workspace = workspace
        self.token = secrets.token_urlsafe(32)
        self.run_session = RunSession(workspace.state_dir / "inspector.json")
        self.expected_host = "127.0.0.1"
        self.origin = "http://127.0.0.1"

    def handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "SmarTrainLearning/1"
            sys_version = ""

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _host_ok(self) -> bool:
                host = (self.headers.get("Host") or "").split(":")[0]
                return host in {self.server.expected_host, "localhost"}  # type: ignore[attr-defined]

            def _auth_ok(self, origin_required: bool = False) -> bool:
                if not self._host_ok() or self.headers.get("X-ST-Token") != service.token:
                    return False
                if origin_required:
                    origin = self.headers.get("Origin")
                    if origin and not origin.startswith(self.server.origin):  # type: ignore[attr-defined]
                        return False
                return True

            def _send(self, status: int, content_type: str, body: str | bytes) -> None:
                raw = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; connect-src 'self'; style-src 'self'; "
                    "script-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'",
                )
                self.end_headers()
                self.wfile.write(raw)

            def _json(self, status: int, data: dict[str, Any]) -> None:
                self._send(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False))

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 2_000_000:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    return {}
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:  # noqa: N802
                if not self._host_ok():
                    self._send(403, "text/plain; charset=utf-8", "Forbidden")
                    return
                path = urlsplit(self.path).path
                if path == "/":
                    page = ui_resource("index.html").replace("__ST_TOKEN__", service.token)
                    self._send(200, "text/html; charset=utf-8", page)
                    return
                if path in ("/app.js", "/styles.css"):
                    name = path[1:]
                    ctype = "text/javascript; charset=utf-8" if name.endswith(".js") else "text/css; charset=utf-8"
                    self._send(200, ctype, ui_resource(name))
                    return
                if not path.startswith("/api/") or not self._auth_ok():
                    self._json(403, {"error": "API forbidden"})
                    return
                query = parse_qs(urlsplit(self.path).query)
                try:
                    if path == "/api/catalog":
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, {"track": track, "units": service.workspace.list_units(track)})
                    elif path == "/api/progress":
                        progress = service.workspace.load_progress()
                        progress["workspace_path"] = str(service.workspace.root)
                        progress["skill_names"] = service.workspace._catalog_data.get("skill_names", {})
                        self._json(200, progress)
                    elif path == "/api/unit":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, service.workspace.unit_view(ident, track))
                    elif path == "/api/code":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, service.workspace.read_code(ident, track))
                    elif path == "/api/run/status":
                        self._json(200, service.run_session.status())
                    elif path == "/api/status":
                        self._json(200, service.workspace.status())
                    else:
                        self._json(404, {"error": "not found"})
                except LearningError as exc:
                    self._json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                if not self._host_ok() or not self._auth_ok(origin_required=False):
                    self._json(403, {"error": "API forbidden"})
                    return
                path = urlsplit(self.path).path
                body = self._read_json()
                try:
                    if path == "/api/code/save":
                        result = service.workspace.save_code(
                            body.get("id", ""),
                            body.get("content", ""),
                            body.get("sha256", ""),
                            body.get("track"),
                        )
                        self._json(200, result)
                    elif path == "/api/check":
                        service.workspace.create_project(body.get("id") or service.workspace.load_progress().get("current_unit"))
                        if body.get("id"):
                            service.workspace.create_project(body["id"], body.get("track"))
                        result = service.workspace.run_check(body.get("task_id"), device=body.get("device"))
                        self._json(200, result)
                    elif path == "/api/hint":
                        self._json(200, service.workspace.reveal_hint(body.get("id")))
                    elif path == "/api/track":
                        self._json(200, service.workspace.set_track(body.get("track", "operator")))
                    elif path == "/api/run":
                        from pathlib import Path

                        ident = body.get("id") or service.workspace.load_progress().get("current_unit")
                        folder = service.workspace.create_project(ident, body.get("track"))
                        code = service.workspace.read_code(ident, body.get("track"))
                        if code.get("editable"):
                            service.run_session.start(Path(code["path"]), folder)
                        else:
                            scripts = sorted(folder.glob("*.py"))
                            if not scripts:
                                self._json(400, {"error": "no runnable script"})
                                return
                            service.run_session.start(scripts[0], folder)
                        self._json(200, service.run_session.status())
                    elif path == "/api/stop":
                        self._json(200, service.run_session.stop())
                    elif path == "/api/open":
                        ident = body.get("id", "")
                        service.workspace.create_project(ident, body.get("track"))
                        self._json(200, service.workspace.unit_view(ident, body.get("track")))
                    else:
                        self._json(404, {"error": "not found"})
                except LearningError as exc:
                    self._json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"error": str(exc)})

        return Handler


def start_learning_ui(
    workspace: LearningWorkspace,
    *,
    port: int = 8765,
    open_browser: bool = True,
    bind: str = "127.0.0.1",
) -> None:
    service = LearningService(workspace)
    handler = service.handler()
    httpd = ThreadingHTTPServer((bind, port), handler)
    httpd.expected_host = bind  # type: ignore[attr-defined]
    httpd.origin = f"http://{bind}"  # type: ignore[attr-defined]
    url = f"http://{bind}:{port}/"
    print(f"SmarTrain learn UI: {url}")
    print("Stop with Ctrl+C")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
