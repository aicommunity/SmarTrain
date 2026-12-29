"""Feedback for Learn practice. The parent decides the outcome independently of logs."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .safe_paths import is_link_or_junction

Diagnostic = dict[str, Any]
RESPONSE_ENV = "SMART_TRAIN_LEARN_RESPONSE"
SUPPORT = ("Откройте вкладку «Вывод» и «Технические сведения». При обращении приложите номер урока, "
           "идентификатор задания, код завершения и последние строки без личных данных.")


def issue(code: str, stage: str, message: str, hint: str, **location: Any) -> Diagnostic:
    return dict(code=code, stage=stage, severity="error", message=message, hint=hint, **location)


class Issues(ValueError):
    """Keep the original first error for CLI callers as well as the full set."""

    def __init__(self, items: list[Diagnostic]):
        self.items = items
        super().__init__(items[0]["message"])


def locate(items: list[Diagnostic], file: str, raw: bytes) -> None:
    """Bind the editor link and a short historical excerpt to the bytes checked."""
    digest = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8-sig", errors="replace").splitlines()
    for item in items:
        if item.get("file") != file:
            continue
        item["sha256"] = digest
        if field := item.get("field"):
            key = re.compile(r'"' + re.escape(field) + r'"\s*:')
            line = next((i for i, row in enumerate(lines, 1) if key.search(row)), None)
            if line:
                item["line"] = line
        line = item.get("line")
        if type(line) is int and 1 <= line <= len(lines):
            item["context"] = lines[line - 1][:200]


def feedback(items: list[Diagnostic], *, unchecked: tuple[str, ...] = ()) -> dict[str, Any]:
    # Keep every finding on disk. Only the UI limits how many are initially visible.
    return dict(diagnostics=items, diagnostics_total=len(items), diagnostics_truncated=False,
                not_checked=list(unchecked))


def failure(items: list[Diagnostic], *, unchecked: tuple[str, ...] = (), timeout: bool = False,
            cancelled: bool = False) -> dict[str, Any]:
    first = items[0]["message"]
    return dict(ok=False, status=4 if cancelled else 3 if timeout else 1, skipped=cancelled,
                timeout=timeout, cancelled=cancelled, detail=first, message=first, exit_code=1,
                **feedback(items, unchecked=unchecked))


def response_env(directory: str, job: dict[str, Any]) -> dict[str, str]:
    return {RESPONSE_ENV: json.dumps([directory, job["job_id"], job["attempt_id"], job["unit_id"]])}


def publish(ident: str, attempt: str | None, items: list[Diagnostic]) -> None:
    """Only invoked by the applied worker. Standalone CLI invocations have no channel."""
    if RESPONSE_ENV not in os.environ:
        return
    directory, job_id, requested, unit_id = json.loads(os.environ[RESPONSE_ENV])
    if ident != unit_id or attempt != requested:
        return
    path = Path(directory) / "response.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(job_id=job_id, attempt_id=attempt, unit_id=ident, diagnostics=items), stream,
                  ensure_ascii=False, allow_nan=False)


def receive(directory: str, job: dict[str, Any]) -> list[Diagnostic] | None:
    path = Path(directory) / "response.json"
    try:
        if not path.is_file() or is_link_or_junction(path) or path.stat().st_size > 1024 * 1024:
            return None
        body = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(body, dict) or any(body.get(k) != job[k] for k in ("job_id", "attempt_id", "unit_id")):
            return None
        items = body.get("diagnostics")
        if not isinstance(items, list):
            return None
        for item in items:
            if not isinstance(item, dict) or item.get("severity") != "error" or not all(
                isinstance(item.get(key), str) and item[key].strip() for key in ("code", "stage", "message", "hint")
            ):
                return None
            if (set(item) - {"code", "stage", "message", "hint", "severity", "file", "line", "field", "sha256", "context"}
                    or ("line" in item and (type(item["line"]) is not int or item["line"] < 1))
                    or any(not isinstance(value, str) for key, value in item.items() if key != "line")):
                return None
        return items
    except (OSError, ValueError, RecursionError):
        return None


def finish_run(job: dict[str, Any], status: dict[str, Any], state: str, directory: str | None) -> str:
    """A missing response can invalidate a run. Feedback never turns failure into success."""
    items = receive(directory, job) if directory else None
    if state == "passed" and directory and items != []:
        state = "failed"
    if state == "passed":
        status.update(feedback([]))
        return state
    if state == "cancelled":
        items = [issue("cancelled", "Запуск", "Задание остановлено.", "Проверьте входные файлы перед повтором.")]
    elif state == "timeout":
        items = [issue("timeout", "Запуск", "Истекло время запуска.", SUPPORT)]
    elif not items:
        code = "missing_response" if directory else "run_failed"
        items = [issue(code, "Запуск", "Не удалось завершить запуск программы.", SUPPORT)]
    status.update(feedback(items, unchecked=("Результаты запуска",)))
    status.update(ok=False, detail=items[0]["message"], message=items[0]["message"])
    return state


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    """Older Python checks printed private examples. Leave the local receipt intact."""
    result = job.get("result") or {}
    if "diagnostics_total" in result or result.get("kind") == "quiz":
        return job
    if (result.get("kind") != "function_returns" and job.get("kind") != "probe"
            and result.get("kind") != "code" and not any(
                token in str(job.get("detail", "")).casefold() for token in ("ожидалось", "solution.py:"))
            and not any(isinstance(item, dict) and ("expected" in item or "traceback" in item)
                        for item in (result.get("diagnostics") or []))):
        return job
    message = ("Функции проверены." if job.get("state") == "passed"
               else "Проверьте функции в solution.py. Повторите проверку, чтобы получить подсказки.")
    if job.get("state") in {"queued", "running"}:
        return job
    cleaned = {k: v for k, v in result.items() if k not in (
        "function_results", "student_output", "stdout_tail", "stderr_tail", "diagnostics", "stdout", "stderr")}
    cleaned.update(detail=message, message=message, legacy_diagnostics_hidden=True)
    return {**job, "result": cleaned, "detail": message, **({"log": message} if "log" in job else {})}
