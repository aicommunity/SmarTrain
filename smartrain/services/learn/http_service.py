"""Local offline learning helper (stdlib HTTP)."""

from __future__ import annotations

import json
import mimetypes
import os
import secrets
import sys
import threading
import time
import uuid
import webbrowser
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import parse_qs, unquote, urlsplit

from smartrain.services.learn import drafts, replays
from smartrain.services.learn.job_metrics import compare_selected_metric_summaries
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.preview import text_preview
from smartrain.services.learn.resources import course_asset_bytes, ui_resource
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction
from smartrain.services.learn.state_lock import StateLock
from smartrain.services.learn.workspace import LearningConflict, LearningError, LearningWorkspace


def public_payload(data: Any) -> Any:
    """Strip legacy solution keys from nested quiz receipts without rewriting history."""
    if isinstance(data, list):
        return [public_payload(item) for item in data]
    if not isinstance(data, dict):
        return data
    if "question_id" in data and "correct" in data:
        safe = {k: data[k] for k in ("question_id", "prompt", "selected", "selected_text", "correct", "message")
                if k in data}
        if data["correct"] is True:
            safe["explanation"] = data.get("explanation", "")
        elif data["correct"] is False:
            safe["hint"] = data.get("hint") or "Вернитесь к примеру в уроке."
        return safe
    return {key: public_payload(value) for key, value in data.items()}


class LearnHTTPServer(ThreadingHTTPServer):
    """Keep enough pending connections for the browser's parallel ES module imports."""

    # Through Python 3.14 the default backlog is five. On Windows a busy
    # accept loop then refuses a module and the whole app fails to initialize.
    request_queue_size = max(64, ThreadingHTTPServer.request_queue_size)


class LearningService:
    def __init__(self, workspace: LearningWorkspace) -> None:
        self.workspace = workspace
        self.token = secrets.token_urlsafe(32)
        self.run_session = RunSession(workspace.state_dir / "inspector.json")
        self.jobs = JobManager(workspace, self.run_session)
        self.instance_id = uuid.uuid4().hex[:12]
        self.ui_version = "learn-ui-2"
        self.httpd: ThreadingHTTPServer | None = None
        self._copies: dict[str, LearningService] = {}

    def _target(self, path: str, values: dict[str, Any], *, post: bool = False) -> LearningService:
        """A stale or unsupported replay request must never fall back to the main project."""
        if "replay_id" not in values:
            return self
        rid = values["replay_id"]
        allowed = {"/api/unit", "/api/code", "/api/project/files", "/api/jobs"}
        if post:
            allowed = {"/api/workspace", "/api/open", "/api/code/draft", "/api/code/save", "/api/jobs",
                       "/api/project/open", "/api/results/open", "/api/results/reveal", "/api/check", "/api/hint"}
        if path not in allowed and not (path.startswith("/api/jobs/") or
                                        (not post and path.startswith("/api/results/"))):
            raise LearningError("Выйдите из учебной копии для этого действия.", status=409)
        with self.workspace.lock:
            _, meta = replays.resolve(self.workspace, rid)
            if (values.get("id", meta["id"]) != meta["id"] or values.get("unit_id", meta["id"]) != meta["id"]
                    or values.get("track", meta["track"]) != meta["track"]):
                raise LearningError("Копия открыта для другого урока или направления.", status=409)
            if post and path == "/api/jobs" and (values.get("kind", "run") not in
                                                  ("check", "run", "probe", "prepare")
                                                  or values.get("force_retrain")):
                raise LearningError("Эта команда меняет исходные данные сравнения.")
            if path == "/api/code/save" and "editor_token" not in values:
                raise LearningError("Откройте редактор учебной копии заново.", status=409)
            if rid not in self._copies:
                self._copies[rid] = LearningService(replays.open_workspace(self.workspace, rid))
            return self._copies[rid]

    def _job_root(self, job_id: str) -> Path:
        job = self.jobs.get(job_id)
        result = job.get("result") or {}
        if job.get("artifacts_removed_at"):
            raise LearningError("Файлы результата удалены.")
        value = result.get("result_path")
        if not value:
            raise LearningError("У задания нет файловых результатов")
        candidate = Path(value)
        if has_link_component(self.workspace.root, candidate):
            raise LearningError("Папка результата содержит символическую ссылку или junction")
        root = candidate.resolve()
        allowed_roots = {self.workspace.results_dir.resolve(), (self.workspace.state_dir / "results").resolve()}
        if not any(allowed in root.parents for allowed in allowed_roots):
            raise LearningError("Папка результата находится вне рабочего пространства")
        if not root.is_dir():
            raise LearningError("Папка результата больше недоступна")
        return root

    def _result_files(self, job_id: str) -> dict[str, Any]:
        root = self._job_root(job_id)
        job = self.jobs.get(job_id)
        patterns = self.workspace.project_manifest(job["unit_id"]).get("artifact_patterns", [])
        entries: list[dict[str, Any]] = []
        for current, dirs, names in os.walk(root, followlinks=False):
            base = Path(current)
            dirs[:] = [name for name in dirs if not is_link_or_junction(base / name)]
            for name in names:
                if name.casefold() == "job.json":
                    continue
                path = base / name
                if len(entries) >= 2000:
                    break
                if is_link_or_junction(path) or not path.is_file():
                    continue
                rel = path.relative_to(root).as_posix()
                suffix = path.suffix.lower()
                kind = "image" if suffix in {".png", ".jpg", ".jpeg", ".webp"} else (
                    "table" if suffix == ".csv" else "model" if suffix in {".pt", ".onnx"} else "file")
                entries.append({"path": rel, "size": path.stat().st_size, "kind": kind,
                                "declared": any(Path(rel).match(pattern) for pattern in patterns)})
            if len(entries) >= 2000:
                break
        return {"job_id": job_id, "unit_id": job["unit_id"], "root": str(root),
                "track": job["track"], "attempt_id": job.get("attempt_id"), "files": entries,
                "truncated": len(entries) >= 2000}

    def _result_path(self, job_id: str, relative: str) -> Path:
        from smartrain.services.learn.workspace import _safe_relative

        root = self._job_root(job_id)
        rel = _safe_relative(relative)
        path = root / rel
        resolved = path.resolve(strict=False)
        if (root.resolve() not in resolved.parents or has_link_component(self.workspace.root, path)
                or not path.is_file()):
            raise LearningError("Файл результата не найден или недоступен")
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if is_link_or_junction(cursor):
                raise LearningError("Символические ссылки и junction в результатах запрещены")
        if path.name.casefold() == "job.json":
            raise LearningError("Служебная запись задания недоступна")
        return path

    def _result_file(self, job_id: str, relative: str):
        path = self._result_path(job_id, relative)
        suffix = path.suffix.lower()
        size = path.stat().st_size
        job = self.jobs.get(job_id)
        if path.name == "learn-result.json" and (job.get("result") or {}).get("legacy_diagnostics_hidden"):
            if size > 4 * 1024 * 1024:
                raise LearningError("Слишком большой отчёт проверки.")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["observations"].update(message=job["detail"], diagnostics=[])
            return {"path": relative, "size": size, "text": json.dumps(data, ensure_ascii=False), "truncated": False}
        if (job.get("result") or {}).get("kind") == "quiz":
            # Never stream raw legacy exercise reports containing the old answer keys.
            if path.name != "learn-result.json" or size > 512 * 1024:
                raise LearningError("Недоступный отчёт теста.")
            data = public_payload(json.loads(path.read_text(encoding="utf-8")))
            return {"path": relative, "size": size, "text": json.dumps(data, ensure_ascii=False), "truncated": False}
        if suffix in {".pt", ".onnx"}:
            info = {"path": relative, "size": size, "preview": False,
                    "message": "Бинарная модель. Для просмотра сведений загружать веса не требуется."}
            report = (self.jobs.get(job_id).get("result") or {}).get("exercise_report")
            if report:
                try:
                    record = self._result_path(job_id, report)
                    if record.stat().st_size <= 4 * 1024 * 1024:
                        items = json.loads(record.read_text(encoding="utf-8"))["artifacts"]
                        name = path.relative_to(record.parent).as_posix()
                        info["sha256"] = next((a["sha256"] for a in items if a["path"] == name), None)
                except (LearningError, ValueError, OSError, KeyError, TypeError):
                    pass  # Older results may lack a readable hash manifest.
            return info
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            if size > 15 * 1024 * 1024:
                raise LearningError("Изображение слишком велико для предпросмотра (лимит 15 МиБ)")
            ctype = mimetypes.guess_type(path.name)[0]
            if ctype not in {"image/png", "image/jpeg", "image/webp"}:
                raise LearningError("Формат изображения не поддерживается")
            return ctype, path.read_bytes()
        if suffix in {".html", ".htm", ".svg"}:
            return {"path": relative, "size": size, "preview": False,
                    "message": "Активная HTML/SVG-разметка не отображается в учебном интерфейсе."}
        if suffix in {".csv", ".json", ".yaml", ".yml", ".txt", ".md", ".py", ".log"}:
            return {"path": relative, **text_preview(path)}
        return {"path": relative, "size": size, "preview": False,
                "message": "Для этого типа файла предпросмотр недоступен."}

    @staticmethod
    def _job_brief(job: dict[str, Any] | None, *, current: bool | None = None) -> dict[str, Any] | None:
        if not job:
            return None
        result = job.get("result") or {}
        return {
            "job_id": job.get("job_id"), "kind": job.get("kind"), "state": job.get("state"),
            "phase": job.get("phase"), "created_at": job.get("created_at"),
            "artifacts_removed_at": job.get("artifacts_removed_at"),
            "finished_at": job.get("finished_at"), "detail": job.get("detail"),
            "ok": result.get("ok"), "stale": result.get("stale", False), "current": current,
        }

    def _check_is_current(self, job: dict[str, Any] | None, unit_id: str, track: str, attempt_id: str) -> bool:
        if not job or job.get("state") != "passed":
            return False
        result = job.get("result") or {}
        if job.get("created_at", 0) < self.workspace.load_progress().get("reset_at", 0):
            return False
        if result.get("stale"):
            return False
        unit = self.workspace.get_unit(unit_id)
        if result.get("unit_version", unit.get("version", 1)) != unit.get("version", 1):
            return False
        task_id = str(result.get("task_id") or job.get("task_id") or "")
        check = self.workspace.checks.get(task_id) or {}
        from .programme import QUIZ_EDITIONS
        if check.get("kind") == "quiz" and not (
                QUIZ_EDITIONS.get(unit_id, 1) <= result.get("editorial_version", 1) <= check.get("editorial_version", 1)):
            return False
        if result.get("check_version", check.get("version", 1)) != check.get("version", 1):
            return False
        try:
            folder = self.workspace.project_dir(unit_id, track, attempt_id)
            fingerprint = self.workspace._source_fingerprint(folder, unit)
        except LearningError:
            return False
        return job.get("input_fingerprint") == fingerprint

    def _attempts(self, unit_id: str, track: str) -> dict[str, Any]:
        unit = self.workspace.get_unit(unit_id)
        if track not in unit["tracks"]:
            raise LearningError(f"unit {unit_id} not in track {track}")
        key = f"{track}:{unit_id}"
        progress = self.workspace.load_progress()
        active_id = (progress.get("active_attempts") or {}).get(key)
        attempts = []
        for index, attempt in enumerate((progress.get("attempts") or {}).get(key, []), start=1):
            attempt_id = attempt.get("id")
            latest = self.jobs.latest(unit_id=unit_id, track=track, attempt_id=attempt_id)
            successful = self.jobs.latest(kind="check", state="passed", unit_id=unit_id,
                                          track=track, attempt_id=attempt_id)
            if (successful or {}).get("created_at", 0) < progress.get("reset_at", 0):
                successful = None
            success_current = self._check_is_current(successful, unit_id, track, str(attempt_id))
            assessment = {}
            if unit["project"]["interaction"] == "code":
                snapshot = {**progress, "active_attempts": {**progress["active_attempts"], key: attempt_id}}
                status = self.workspace._assessment(unit, snapshot, track)
                assessment = {field: status[field] for field in ("mastered", "completed", "needs_recheck")}
            attempts.append({
                **assessment,
                "id": attempt_id, "number": index, "created_at": attempt.get("created_at"),
                "active": attempt_id == active_id, "branched_from": attempt.get("branched_from"),
                "latest_job": self._job_brief(latest),
                "latest_successful_check": self._job_brief(successful, current=success_current),
            })
        return {"unit_id": unit_id, "track": track, "active_attempt_id": active_id, "attempts": attempts}

    def compare_jobs(self, job_id: str, selected_job_id: str) -> dict[str, Any]:
        current = self.jobs.get(job_id)
        selected = self.jobs.get(selected_job_id)
        if current.get("kind") not in {"run", "check"} or selected.get("kind") not in {"run", "check"}:
            raise LearningError("Сравнивать можно только результаты запуска или проверки")
        if current.get("state") != "passed" or selected.get("state") != "passed":
            raise LearningError("Оба задания должны завершиться успешно")
        if current.get("unit_id") != selected.get("unit_id") or current.get("track") != selected.get("track"):
            raise LearningError("Выберите задания одного урока и маршрута")
        unit_id, track = str(current.get("unit_id") or ""), str(current.get("track") or "")
        unit = self.workspace.get_unit(unit_id)
        if track not in unit["tracks"]:
            raise LearningError("Маршрут не соответствует выбранному уроку")
        if current.get("attempt_id") == selected.get("attempt_id"):
            raise LearningError("Выберите задание из другой попытки")
        progress = self.workspace.load_progress()
        registered = {
            str(item.get("id"))
            for item in (progress.get("attempts") or {}).get(f"{track}:{unit_id}", [])
            if isinstance(item, dict) and item.get("id")
        }
        if current.get("attempt_id") not in registered or selected.get("attempt_id") not in registered:
            raise LearningError("Попытка одного из заданий не зарегистрирована для этого урока")
        result = compare_selected_metric_summaries(
            {**current, "current_unit_version": unit.get("version", 1)}, selected,
        )
        return {
            **result,
            "unit_id": unit_id,
            "track": track,
            "current_job_id": current.get("job_id"),
            "current_attempt_id": current.get("attempt_id"),
        }

    def comparison_options(self, job_id: str) -> dict[str, Any]:
        current = self.jobs.get(job_id)
        if current.get("state") != "passed" or current.get("kind") not in {"run", "check"}:
            raise LearningError("Сначала выберите успешное задание с результатами")
        unit_id, track = str(current.get("unit_id") or ""), str(current.get("track") or "")
        unit = self.workspace.get_unit(unit_id)
        if track not in unit["tracks"]:
            raise LearningError("Маршрут не соответствует выбранному уроку")
        progress = self.workspace.load_progress()
        attempts = (progress.get("attempts") or {}).get(f"{track}:{unit_id}", [])
        numbers = {str(item.get("id")): index for index, item in enumerate(attempts, start=1)
                   if isinstance(item, dict) and item.get("id")}
        if current.get("attempt_id") not in numbers:
            raise LearningError("Попытка задания не зарегистрирована для этого урока")
        options = []
        for job in self.jobs.list_jobs(unit_id=unit_id, track=track, state="passed", limit=500):
            attempt_id = job.get("attempt_id")
            if (job.get("kind") not in {"run", "check"} or attempt_id == current.get("attempt_id")
                    or attempt_id not in numbers or not job.get("metric_summaries")
                    or isinstance(job.get("result"), dict) and job["result"].get("stale")):
                continue
            options.append({
                "job_id": job.get("job_id"), "attempt_id": attempt_id,
                "attempt_number": numbers[attempt_id], "created_at": job.get("created_at"),
                "kind": job.get("kind"), "unit_version": job.get("unit_version", 1),
            })
        return {"unit_id": unit_id, "track": track, "jobs": options}

    def _unit_view(self, unit_id: str, track: str) -> dict[str, Any]:
        view = self.workspace.unit_view(unit_id, track)
        key = f"{track}:{unit_id}"
        attempt_id = (self.workspace.load_progress().get("active_attempts") or {}).get(key)
        if unit_id == "ult_02_train":
            view["experiment_baseline"] = self.jobs.experiment_baseline(track)
        if unit_id in {"ult_03_val", "ult_04_predict", "ult_05_export"}:
            folder = self.workspace.project_dir(unit_id, track)
            receipt = self.workspace._project_file(folder, "inputs/checkpoint.json")
            if receipt.is_file():
                try:
                    view["selected_checkpoint"] = {"attempt_id": json.loads(receipt.read_text(encoding="utf-8"))["attempt_id"]}
                except (ValueError, KeyError, TypeError):
                    view["selected_checkpoint"] = {"attempt_id": "проверьте выбранные веса"}
        view["starter_update"] = self.workspace.starter_update(unit_id, track)
        view["attempts"] = self._attempts(unit_id, track)["attempts"]
        view["latest_job"] = self.jobs.latest(unit_id=unit_id, track=track, attempt_id=attempt_id)
        successful = self.jobs.latest(
            kind="check", state="passed", unit_id=unit_id, track=track, attempt_id=attempt_id,
        )
        cutoff = self.workspace.load_progress().get("reset_at", 0)
        if (view["latest_job"] or {}).get("created_at", 0) < cutoff or (
                view["interaction"] == "quiz" and view["needs_recheck"] and not view["quiz_history"]):
            view["latest_job"] = None
        if (successful or {}).get("created_at", 0) < cutoff:
            successful = None
        view["latest_successful_check"] = self._job_brief(
            successful, current=self._check_is_current(successful, unit_id, track, str(attempt_id)),
        )
        verification = (self.workspace.load_progress().get("verified_files") or {}).get(key) or {}
        if view.get("requirements"):
            earned = view["requirements"]["earned"]
            view["verified_result_id"] = next((earned[p]["job_id"] for p in ("project", "code", "transfer", "practice")
                                               if p in earned), None)
        else:
            view["verified_result_id"] = verification.get("result_id") if verification.get("attempt_id") == attempt_id else None
        if self.workspace.replay:
            view["replay"] = {k: self.workspace.replay[k] for k in ("replay_id", "mode", "phase")}
            view["starter_update"] = None
            view["experiment_baseline"] = None
        elif view.get("has_transfer"):
            view["stages"] = replays.describe(self.workspace, view)
        return view

    def handler(self) -> type[BaseHTTPRequestHandler]:
        service = self
        primary = self

        class Handler(BaseHTTPRequestHandler):
            server: LearnHTTPServer
            server_version = "SmarTrainLearning/1"
            sys_version = ""

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _host_ok(self) -> bool:
                host = (self.headers.get("Host") or "").lower()
                return host in {f"{name}:{self.server.server_port}" for name in ("127.0.0.1", "localhost")} or (
                    host in {"127.0.0.1", "localhost"}
                )

            def _auth_ok(self, origin_required: bool = False) -> bool:
                return self._auth_error(origin_required) is None

            def _auth_error(self, origin_required: bool = False) -> dict[str, str] | None:
                if not self._host_ok():
                    return {"code": "host_forbidden", "error": "Host заголовок не разрешён"}
                if self.headers.get("X-ST-Token") != service.token:
                    return {"code": "token_invalid", "error": "Токен учебной сессии недействителен"}
                origin = self.headers.get("Origin")
                if origin_required and origin:
                    request_host = (self.headers.get("Host") or "").casefold()
                    try:
                        if urlsplit(origin).netloc.casefold() != request_host:
                            return {"code": "origin_forbidden", "error": "Origin заголовок не разрешён"}
                    except ValueError:
                        return {"code": "origin_forbidden", "error": "Origin заголовок не разрешён"}
                return None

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
                    "script-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'",
                )
                try:
                    self.end_headers()
                    self.wfile.write(raw)
                except ConnectionError:
                    # Reloading cancels outstanding requests. There is no client
                    # left to receive a second response from the error handler.
                    self.close_connection = True

            def _json(self, status: int, data: dict[str, Any]) -> None:
                self._send(status, "application/json; charset=utf-8", json.dumps(public_payload(data), ensure_ascii=False))

            def _read_json(self) -> dict[str, Any]:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError as exc:
                    raise LearningError("Некорректный Content-Length") from exc
                if length > 2_000_000:
                    raise LearningError("Запрос превышает лимит 2 МБ", code="request_too_large", status=413)
                if length < 0:
                    raise LearningError("Некорректный Content-Length")
                if length == 0:
                    return {}
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeError, ValueError) as exc:
                    raise LearningError("Ожидается JSON в кодировке UTF-8") from exc
                if not isinstance(data, dict):
                    raise LearningError("Ожидается JSON-объект")
                return data

            def do_GET(self) -> None:  # noqa: N802
                service = primary
                path = urlsplit(self.path).path
                if not self._host_ok():
                    if path.startswith("/api/"):
                        self._json(403, {"code": "host_forbidden", "error": "Host заголовок не разрешён"})
                    else:
                        self._send(403, "text/plain; charset=utf-8", "Forbidden")
                    return
                if path == "/":
                    page = ui_resource("index.html").replace("__ST_TOKEN__", service.token)
                    self._send(200, "text/html; charset=utf-8", page)
                    return
                if path[1:] in UI_STATIC_FILES:
                    name = path[1:]
                    ctype = "text/javascript; charset=utf-8" if name.endswith(".js") else "text/css; charset=utf-8"
                    self._send(200, ctype, ui_resource(name))
                    return
                if path.startswith("/course-assets/"):
                    relative = unquote(path[len("/course-assets/") :])
                    try:
                        payload = course_asset_bytes(relative)
                    except (FileNotFoundError, ValueError):
                        self._send(404, "text/plain; charset=utf-8", "Not found")
                        return
                    ctype = mimetypes.guess_type(relative)[0] or "application/octet-stream"
                    self._send(200, ctype, payload)
                    return
                if not path.startswith("/api/"):
                    self._json(404, {"error": "not found"})
                    return
                auth_error = self._auth_error()
                if auth_error:
                    self._json(403, auth_error)
                    return
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                try:
                    service = primary._target(path, {k: v[0] for k, v in query.items()})
                    if path == "/api/catalog":
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, {"track": track, "units": service.workspace.list_units(track)})
                    elif path == "/api/profile":
                        self._json(200, {"profile": service.workspace.learner_profile()})
                    elif path == "/api/progress":
                        progress = service.workspace.public_progress()
                        progress["workspace_path"] = str(service.workspace.root)
                        progress["skill_names"] = service.workspace._catalog_data.get("skill_names", {})
                        self._json(200, progress)
                    elif path == "/api/unit":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, service._unit_view(ident, track))
                    elif path == "/api/checkpoints":
                        from smartrain.services.learn.lesson_inputs import checkpoint_options
                        self._json(200, {"checkpoints": checkpoint_options(service.workspace, service.jobs,
                            query.get("id", [""])[0], query.get("track", [service.workspace.load_progress()["track"]])[0])})
                    elif path == "/api/attempts":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, service._attempts(ident, track))
                    elif path == "/api/applied":
                        from .applied import view
                        try:
                            self._json(200, view(service.workspace, {k: v[0] for k, v in query.items()}))
                        except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
                            raise LearningError(str(exc)) from exc
                    elif path == "/api/code":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        rel = query.get("path", [None])[0]
                        self._json(200, drafts.open_file(service.workspace, ident, track, rel))
                    elif path == "/api/project/files":
                        ident = query.get("id", [""])[0]
                        track = query.get("track", [service.workspace.load_progress()["track"]])[0]
                        self._json(200, {"files": service.workspace.project_files(ident, track)})
                    elif path == "/api/jobs/compare":
                        current_id = query.get("job_id", [""])[0]
                        selected_id = query.get("against", [""])[0]
                        if not current_id or not selected_id:
                            raise LearningError("Укажите job_id и against")
                        self._json(200, service.compare_jobs(current_id, selected_id))
                    elif path == "/api/jobs/comparison-options":
                        current_id = query.get("job_id", [""])[0]
                        if not current_id:
                            raise LearningError("Укажите job_id")
                        self._json(200, service.comparison_options(current_id))
                    elif path.startswith("/api/jobs/"):
                        job_id = path.rsplit("/", 1)[-1]
                        self._json(200, service.jobs.get(job_id))
                    elif path == "/api/storage":
                        from smartrain.services.learn.storage import storage_status
                        self._json(200, storage_status(service.workspace, service.jobs, query.get("offset", [0])[0]))
                    elif path == "/api/jobs":
                        try:
                            limit = max(1, min(50, int(query.get("limit", [50])[0])))
                            offset = max(0, int(query.get("offset", [0])[0]))
                        except ValueError as exc:
                            raise LearningError("limit должен быть целым числом") from exc
                        jobs = service.jobs.list_jobs(
                            unit_id=query.get("unit_id", [None])[0],
                            track=query.get("track", [None])[0],
                            attempt_id=query.get("attempt_id", [None])[0],
                            kind=query.get("kind", [None])[0],
                            state=query.get("state", [None])[0],
                            limit=limit, offset=offset,
                        )
                        self._json(200, {"jobs": jobs, "offset": offset, "next_offset": offset + limit if len(jobs) == limit else None})
                    elif path.startswith("/api/results/") and path.endswith("/files"):
                        job_id = path.split("/")[3]
                        self._json(200, service._result_files(job_id))
                    elif path.startswith("/api/results/") and path.endswith("/file"):
                        job_id = path.split("/")[3]
                        rel = query.get("path", [""])[0]
                        result_file = service._result_file(job_id, rel)
                        if isinstance(result_file, dict):
                            self._json(200, result_file)
                        else:
                            ctype, payload = result_file
                            self._send(200, ctype, payload)
                    elif path == "/api/run/status":
                        current = service.jobs.latest(kind="run")
                        if current is None:
                            self._json(200, service.run_session.status())
                        else:
                            state = current.get("state")
                            self._json(200, {
                                "running": state in {"queued", "running"},
                                "outcome": "running" if state in {"queued", "running"} else state,
                                "script": current.get("result", {}).get("script"),
                                "exit_code": current.get("exit_code"),
                                "log": current.get("log", ""),
                                "log_truncated": current.get("log_truncated", False),
                                "job_id": current.get("job_id"),
                                "started_at": current.get("started_at"),
                                "ts": time.time(),
                            })
                    elif path == "/api/glossary":
                        from smartrain.services.learn.catalog import load_glossary

                        self._json(200, {"terms": load_glossary()})
                    elif path == "/api/status":
                        status = service.workspace.status()
                        status.update({"instance_id": service.instance_id, "ui_version": service.ui_version})
                        self._json(200, status)
                    else:
                        self._json(404, {"error": "not found"})
                except LearningError as exc:
                    self._json(exc.status, {"code": exc.code, "error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                auth_error = self._auth_error(origin_required=True)
                if auth_error:
                    self._json(403, auth_error)
                    return
                path = urlsplit(self.path).path
                try:
                    body = self._read_json()
                    if "replay_id" in parse_qs(urlsplit(self.path).query, keep_blank_values=True):
                        raise LearningError("Для записи укажите учебную копию в теле запроса.", status=409)
                    service = primary._target(path, body, post=True)
                    if path == "/api/replays/result":
                        self._json(200, replays.review(service.workspace, body))
                        return
                    if path == "/api/replays":
                        outcome = replays.manage(service.workspace, body)
                        if body.get("replace_id") and not body.get("preview"):
                            service._copies.pop(body["replace_id"], None)
                        self._json(200, outcome)
                        return
                    if path == "/api/profile":
                        self._json(200, {"profile": service.workspace.save_learner_profile(body)})
                    elif path == "/api/progress/reset":
                        if body.get("confirm") is not True:
                            raise LearningError("Подтвердите сброс прогресса.")
                        with service.jobs._lock:
                            outcome = service.workspace.reset_progress()
                            primary._copies.clear()
                            self._json(200, outcome)
                        return
                    if path == "/api/storage/cleanup":
                        from smartrain.services.learn.storage import (
                            cleanup_experiments,
                            cleanup_replays,
                            cleanup_results,
                        )
                        if body.get("experiments") is True:
                            self._json(200, cleanup_experiments(service.workspace, service.jobs,
                                                                dry_run=body.get("dry_run") is not False,
                                                                fingerprint=body.get("fingerprint")))
                            return
                        if body.get("replays") is True:
                            dry_run = body.get("dry_run") is not False
                            outcome = cleanup_replays(service.workspace, service.jobs,
                                                      dry_run=dry_run,
                                                      fingerprint=body.get("fingerprint"))
                            if not dry_run:
                                for item in outcome.get("files") or []:
                                    primary._copies.pop(item.get("replay_id", ""), None)
                            self._json(200, outcome)
                            return
                        self._json(200, cleanup_results(service.workspace, service.jobs, body.get("job_ids"),
                                                        dry_run=body.get("dry_run") is not False,
                                                        fingerprint=body.get("fingerprint")))
                        return
                    if path == "/api/session/shutdown":
                        self._json(202, {"status": "shutting_down", "instance_id": service.instance_id})
                        # BaseHTTPRequestHandler must finish its response before shutdown starts.
                        threading.Thread(target=service.shutdown_server, name="learn-shutdown", daemon=True).start()
                        return
                    if path == "/api/models/prepare":
                        self._json(200, service.workspace.prepare_model(str(body.get("name") or "")))
                        return
                    if path == "/api/code/draft":
                        action = "discard" if body.get("discard") is True else "draft"
                        self._json(200, drafts.change(service.workspace, body, action))
                    elif path == "/api/code/save" and "editor_token" in body:
                        self._json(200, drafts.change(service.workspace, body, "save"))
                    elif path == "/api/code/save":
                        result = service.workspace.save_code(
                            body.get("id", ""),
                            body.get("content", ""),
                            body.get("expected_sha256", body.get("sha256", "")),
                            body.get("track"),
                            body.get("path"),
                        )
                        self._json(200, result)
                    elif path == "/api/workspace":
                        ident = body.get("id", "")
                        folder = service.workspace.create_project(ident, body.get("track"))
                        track = body.get("track") or service.workspace.load_progress()["track"]
                        service.workspace.record_activity("unit_opened", track=track, unit_id=ident)
                        self._json(200, {"path": str(folder), "unit": service._unit_view(ident, track)})
                    elif path == "/api/starter/update":
                        self._json(200, service.workspace.update_starter(
                            body.get("id", ""), body.get("track") or service.workspace.load_progress()["track"],
                            body.get("sha256", "")))
                    elif path in {"/api/results/open", "/api/results/reveal"}:
                        job_id = str(body.get("job_id", ""))
                        job = service.jobs.get(job_id)
                        if (job["unit_id"] != body.get("id") or job["track"] != body.get("track")
                                or job.get("attempt_id") != body.get("attempt_id")):
                            raise LearningError("Результат не относится к выбранной попытке")
                        selected = None
                        if path.endswith("/reveal"):
                            selected = service._result_path(job_id, str(body.get("path", "")))
                        folder = selected.parent if selected else service._job_root(job_id)
                        self._json(200, service.workspace.open_folder(folder, selected))
                    elif path == "/api/project/open":
                        self._json(200, service.workspace.open_project_folder(
                            body.get("id", ""), body.get("track"), body.get("attempt_id")))
                    elif path == "/api/attempts/upgrade":
                        self._json(200, service.workspace.upgrade(
                            body.get("id", ""), body.get("track", "operator"), body.get("attempt_id"),
                            preview=body.get("preview") is not False, expected=body.get("plan")))
                    elif path == "/api/new-attempt":
                        self._json(200, service.jobs.new_attempt(body.get("id", ""), body.get("track"),
                                    body.get("path"), body.get("content"),
                                    editor=body if "editor_token" in body else None))
                    elif path == "/api/inputs/checkpoint":
                        from smartrain.services.learn.lesson_inputs import bind_checkpoint
                        self._json(200, bind_checkpoint(service.workspace, service.jobs, body.get("id", ""),
                            body.get("track") or service.workspace.load_progress()["track"], body.get("job_id", "")))
                    elif path == "/api/attempts/activate":
                        try:
                            result = service.jobs.activate_attempt(
                                body.get("id", ""), body.get("track") or service.workspace.load_progress()["track"],
                                body.get("attempt_id", ""),
                            )
                            result["unit"] = service._unit_view(result["unit_id"], result["track"])
                            self._json(200, result)
                        except LearningError as exc:
                            self._json(exc.status, {"code": exc.code, "error": str(exc)})
                    elif path == "/api/storage":
                        from smartrain.services.learn.storage import storage_status
                        self._json(200, storage_status(service.workspace, service.jobs))
                    elif path == "/api/jobs":
                        try:
                            result = service.jobs.start(body.get("kind", "run"), body.get("id", ""),
                                                        body.get("track") or service.workspace.load_progress()["track"],
                                                        task_id=body.get("task_id"), device=body.get("device"),
                                                        answers=body.get("answers"), demo_id=body.get("demo_id"),
                                                        model_name=body.get("model_name"),
                                                        force_retrain=body.get("force_retrain", False),
                                                        project_mode=body.get("project_mode"),
                                                        source_job_id=body.get("source_job_id"),
                                                        baseline_sha256=body.get("baseline_sha256"))
                            self._json(202, result)
                        except LearningError as exc:
                            self._json(exc.status, {"code": exc.code, "error": str(exc)})
                    elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                        job_id = path.split("/")[3]
                        self._json(200, service.jobs.cancel(job_id))
                    elif path.startswith("/api/jobs/") and path.endswith("/input"):
                        job_id = path.split("/")[3]
                        self._json(200, service.jobs.input(job_id, str(body.get("value", ""))))
                    elif path == "/api/check":
                        unit_id = body.get("id")
                        track = body.get("track") or service.workspace.load_progress()["track"]
                        job = service.jobs.start("check", unit_id or "", track,
                                                 task_id=body.get("task_id"), device=body.get("device"),
                                                 answers=body.get("answers"))
                        while job.get("state") in {"queued", "running"}:
                            time.sleep(0.05)
                            job = service.jobs.get(job["job_id"])
                        result = job.get("result") or {
                            "ok": False, "status": 2, "detail": job.get("detail", "Проверка завершилась без результата."),
                            "unit_id": job.get("unit_id"), "track": job.get("track"),
                            "attempt_id": job.get("attempt_id"), "phase": job.get("phase"),
                        }
                        self._json(200, result)
                    elif path == "/api/self-check/review":
                        self._json(200, service.workspace.review_self_check(
                            body.get("id", ""), body.get("track", ""), body.get("question_id", ""),
                            body.get("submission_id", "")))
                    elif path == "/api/self-check":
                        self._json(200, service.workspace.self_check(body.get("id", ""), body.get("track"),
                                                                     body.get("answers")))
                    elif path == "/api/hint":
                        self._json(200, service.workspace.reveal_hint(body.get("id"), body.get("track")))
                    elif path == "/api/track":
                        self._json(200, service.workspace.set_track(body.get("track", "operator")))
                    elif path == "/api/run":
                        job = service.jobs.start("run", body.get("id", ""),
                                                 body.get("track") or service.workspace.load_progress()["track"])
                        self._json(202, job)
                    elif path == "/api/stop":
                        self._json(200, primary.cancel_all_active())
                    elif path == "/api/open":
                        self._json(200, service.workspace.open_external_file(
                            body.get("id", ""), body.get("track"), body.get("path"), body.get("attempt_id")))
                    else:
                        self._json(404, {"error": "not found"})
                except LearningConflict as exc:
                    self._json(409, {"error": str(exc), "path": exc.path,
                                     "expected_sha256": exc.expected_sha256,
                                     "current_sha256": exc.current_sha256,
                                     "disk_content": exc.disk_content})
                except LearningError as exc:
                    self._json(exc.status, {"code": exc.code, "error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"error": str(exc)})

        return Handler

    def cancel_all_active(self) -> dict[str, Any]:
        """Cancel any active job in the main workspace or in an active replay copy."""
        cancelled: dict[str, Any] | None = None
        for child in list(self._copies.values()):
            if child.jobs.active_job() is not None:
                cancelled = child.jobs.cancel_active()
        main_result = self.jobs.cancel_active()
        return cancelled if cancelled is not None else main_result

    def shutdown_server(self) -> None:
        """Cancel the active execution and stop serve_forever from a worker thread."""
        try:
            self.cancel_all_active()
        finally:
            server = self.httpd
            if server is not None:
                server.shutdown()


# Every module the page loads must be listed: anything else under / is a 404.
UI_STATIC_FILES = frozenset({
    "app.js", "api.js", "applied.js", "assignment.js", "catalog.js", "navigation.js", "profile.js", "dom.js", "drafts.js", "editor.js", "lesson.js", "log.js",
    "maintenance.js", "replays.js", "metrics.js", "quiz.js", "results.js", "service.js", "theme.js", "styles.css",
})


def warm_device_probe() -> threading.Thread:
    """Resolve the training device once in the background while the page loads.

    The probe imports torch (several seconds on Windows). Without warming, the learner's first
    «Запустить» or «Проверить» waited for it before the job even started (U36)."""
    def probe() -> None:
        try:
            from smartrain.services.learn.device_policy import resolve_learn_device

            resolve_learn_device(None)
        except Exception:  # noqa: BLE001 - a failed warm-up only means the first job resolves it itself
            pass

    thread = threading.Thread(target=probe, name="learn-device-probe", daemon=True)
    thread.start()
    return thread


def _exclusive_service(function):
    @wraps(function)
    def start(workspace, *args, **kwargs):
        lease = StateLock(workspace.state_dir / "service.lock", timeout=0)
        try:
            lease.__enter__()
        except TimeoutError as exc:
            raise LearningError("Для этой учебной папки уже запущен сервис Learn") from exc
        try:
            return function(workspace, *args, **kwargs)
        finally:
            lease.__exit__(None, None, None)
    return start


@_exclusive_service
def start_learning_ui(
    workspace: LearningWorkspace,
    *,
    port: int = 8765,
    open_browser: bool = True,
    bind: str = "127.0.0.1",
    launcher_ready: bool = False,
    readiness_stream: TextIO | None = None,
) -> None:
    bind = bind.strip().lower()
    if bind == "0.0.0.0":
        print("Learn работает только локально. Используется 127.0.0.1.", file=sys.stderr)
    elif bind not in {"127.0.0.1", "localhost"}:
        raise LearningError("Learn доступен только на этом компьютере. Укажите 127.0.0.1 или localhost.")
    bind = "127.0.0.1"
    service = LearningService(workspace)
    warm_device_probe()
    handler = service.handler()
    httpd = LearnHTTPServer((bind, port), handler)
    service.httpd = httpd
    httpd.daemon_threads = True
    _, actual_port = httpd.server_address[:2]
    httpd.expected_host = bind  # type: ignore[attr-defined]
    httpd.origin = f"http://{bind}"  # type: ignore[attr-defined]
    url = f"http://{bind}:{actual_port}/"
    if launcher_ready:
        payload = {"protocol": 1, "url": url, "token": service.token,
                   "instance_id": service.instance_id, "pid": os.getpid()}
        print("SMARTRAIN_LEARN_READY\t" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
              file=readiness_stream or sys.__stdout__, flush=True)
    else:
        print(f"SmarTrain learn UI: {url}")
        print("Stop with Ctrl+C")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        if not launcher_ready:
            print("\nStopped.")
    finally:
        try:
            service.cancel_all_active()
        except Exception as exc:  # noqa: BLE001
            print(f"Не удалось корректно остановить задание: {exc}", file=sys.stderr)
        httpd.server_close()
