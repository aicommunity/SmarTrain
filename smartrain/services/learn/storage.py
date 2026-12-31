"""Explicit, previewable cleanup of owned result copies and unused weights; learner projects are never targets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from smartrain.services.learn.applied_storage import unused_runs
from smartrain.services.learn.jobs import WorkspaceJobLease
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction
from smartrain.services.learn.workspace import LearningError


def tree_size(root: Path) -> int:
    total = 0
    for current, dirs, names in os.walk(root, followlinks=False):
        base = Path(current)
        dirs[:] = [name for name in dirs if not is_link_or_junction(base / name)]
        for name in names:
            path = base / name
            if not is_link_or_junction(path):
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
    return total


def _protection(progress, jobs):
    protected = {value.get("result_id"): "Подтверждает освоение урока"
                 for value in progress.get("verified_files", {}).values()}
    for runs in progress.get("project_runs", {}).values():
        for record in runs.values():
            protected[record["job_id"]] = "Используется в итоговом проекте"
    for group in progress.get("requirements", {}).values():
        for entry in group.values():
            protected[entry.get("job_id")] = "Подтверждает часть задания"
    attempts = [item for group in progress.get("attempts", {}).values() for item in group]
    for entry in [*attempts, *jobs]:
        for job_id in entry.get("input_job_ids") or []:
            protected[job_id] = "Используется в другом задании"
    for job in jobs:
        if job.get("state") in {"queued", "running"}:
            protected[job["job_id"]] = "Задание выполняется"
    protected.pop(None, None)
    return protected


def _conflict(message="Состав результатов изменился. Проверьте список ещё раз."):
    return LearningError(message, code="cleanup_conflict", status=409)


def _unreadable(error):
    raise _conflict() from error


def _inventory(root):
    """Size, number of files and a digest that changes with any file in the folder."""
    size = 0
    count = 0
    digest = hashlib.sha256()
    for current, dirs, names in os.walk(root, followlinks=False, onerror=_unreadable):
        files = set(names)
        for name in sorted(dirs + names):
            path = Path(current) / name
            if is_link_or_junction(path):
                raise _conflict("В папке обнаружена ссылка. Очистка отменена.")
            stat = path.stat()
            digest.update(repr((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode())
            if name in files:
                size += stat.st_size
                count += int(name.casefold() != "job.json")
        dirs.sort()
    return size, count, digest.hexdigest()


def _describe(workspace, job, protected):
    result = job.get("result") or {}
    value = result.get("result_path")
    if not value or job.get("artifacts_removed_at") or result.get("kind") == "quiz":
        return None
    jid = job["job_id"]
    uid = job.get("unit_id")
    unit = workspace.get_unit(uid) if uid else {}
    if (unit.get("project") or {}).get("interaction") == "quiz" and job.get("kind") == "check":
        return None
    root = Path(value)
    allowed = (workspace.state_dir / "results").resolve()
    if has_link_component(workspace.root, root) or allowed not in root.resolve().parents or not root.is_dir():
        return None
    root = root.resolve()
    owner = root.relative_to(allowed).parts[0]
    ids = {jid, result.get("job_id") or jid}
    if not any(owner in (i, i[:8], i[:12], i[:16]) for i in ids):
        return None
    reason = next((protected[i] for i in ids if i in protected), "")
    size, count, manifest = _inventory(root)
    if not count:
        return None
    return {"job_id": jid, "path": str(root), "bytes": size, "manifest": manifest,
            "title": unit.get("title", uid or jid), "attempt_id": job.get("attempt_id"),
            "kind": job.get("kind"), "state": job.get("state"), "created_at": job.get("created_at"),
            "protected_reason": reason}


def _unused_bytes(workspace) -> int:
    try:
        return sum(tree_size(run) for run in unused_runs(workspace))
    except (OSError, ValueError):
        return 0


def storage_status(workspace, jobs, offset=0) -> dict:
    try:
        offset = max(0, int(offset))
    except (ValueError, TypeError) as exc:
        raise LearningError("Укажите номер первой записи") from exc
    with jobs._lock:
        rows = [dict(j) for j in jobs._jobs.values()]
    protected = _protection(workspace.load_progress(), rows)
    files = []
    for job in sorted(rows, key=lambda x: x.get("created_at", 0), reverse=True):
        try:
            item = _describe(workspace, job, protected)
        except (OSError, LearningError):
            continue
        if item:
            files.append(item)
    return {"automatic_cleanup": False, "total": len(files), "offset": offset,
            "results_bytes": tree_size(workspace.state_dir / "results"),
            "models_bytes": tree_size(workspace.state_dir / "assets" / "models"),
            "replays_bytes": tree_size(workspace.state_dir / "r"),
            "experiments_bytes": tree_size(workspace.state_dir / "exp"),
            "unused_experiments_bytes": _unused_bytes(workspace),
            "available_bytes": sum(item["bytes"] for item in files if not item["protected_reason"]),
            "jobs": files[offset:offset + 50]}


def cleanup_results(workspace, jobs, job_ids, *, dry_run: bool = True, fingerprint=None) -> dict:
    if not isinstance(job_ids, list) or not 1 <= len(job_ids) <= 50 or not all(isinstance(x, str) for x in job_ids):
        raise LearningError("Выберите от 1 до 50 результатов")
    with WorkspaceJobLease(workspace, "cleanup"), jobs._lock, workspace.lock:
        protected = _protection(workspace.load_progress(), jobs._jobs.values())
        plans = []
        for jid in sorted(set(job_ids)):
            if jid in protected:
                raise _conflict("Результат используется. " + protected[jid] + ".")
            if jid not in jobs._jobs:
                raise _conflict()
            try:
                item = _describe(workspace, jobs._jobs[jid], protected)
            except OSError as exc:
                raise _conflict() from exc
            if not item or item["protected_reason"]:
                raise _conflict()
            plans.append(item)
        stamp = hashlib.sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest()
        if dry_run:
            return {"dry_run": True, "files": plans, "bytes": sum(item["bytes"] for item in plans),
                    "fingerprint": stamp}
        if fingerprint != stamp:
            raise _conflict()
        deleted, remaining = [], []
        for item in plans:
            try:
                job = jobs.get(item["job_id"])
                root = Path(item["path"])
                if _describe(workspace, job, protected) != item:
                    raise _conflict()
                shutil.rmtree(root)
                job["artifacts_removed_at"] = time.time()
                jobs._write(job)
                deleted.append(item)
            except (OSError, LearningError) as exc:
                remaining.append({**item, "error": str(exc)})
        return {"dry_run": False, "files": deleted, "remaining": remaining,
                "bytes": sum(item["bytes"] for item in deleted)}


def cleanup_experiments(workspace, jobs, *, dry_run: bool = True, fingerprint=None) -> dict:
    """Remove trained weights that no saved report of any attempt uses."""
    with WorkspaceJobLease(workspace, "cleanup"), jobs._lock, workspace.lock:
        try:
            plans = []
            for run in unused_runs(workspace):
                size, _, manifest = _inventory(run)
                plans.append({"path": str(run), "bytes": size, "manifest": manifest})
        except (OSError, ValueError) as exc:
            raise _conflict("Не удалось проверить, какие веса нужны отчётам. Ничего не удалено.") from exc
        stamp = hashlib.sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest()
        if dry_run:
            return {"dry_run": True, "files": plans, "bytes": sum(item["bytes"] for item in plans),
                    "fingerprint": stamp}
        if fingerprint != stamp:
            raise _conflict()
        deleted, remaining = [], []
        for item in plans:
            try:
                shutil.rmtree(item["path"])
                deleted.append(item)
            except OSError as exc:
                remaining.append({**item, "error": str(exc)})
        return {"dry_run": False, "files": deleted, "remaining": remaining,
                "bytes": sum(item["bytes"] for item in deleted)}


_REPLAY_DIR_RE = re.compile(r"[0-9a-f]{8,16}")
_REPLAY_SLOT_RE = re.compile(r"[0-9a-f]{64}\.json")


def _replay_label(workspace, folder: Path) -> str:
    ctx = folder / "context.json"
    if not ctx.is_file() or is_link_or_junction(ctx):
        return "Учебная копия"
    try:
        meta = json.loads(ctx.read_text(encoding="utf-8"))
        ident = str(meta.get("id") or "")
        phase = "Задание 2" if meta.get("phase") == "transfer" else "Задание 1"
        title = workspace.units.get(ident, {}).get("title") or ident or "Учебная копия"
        return f"{title} · {phase}"
    except (OSError, ValueError, TypeError):
        return "Учебная копия"


def cleanup_replays(workspace, jobs, *, dry_run: bool = True, fingerprint=None) -> dict:
    """Explicitly preview and remove non-credit replay folders without touching main attempts."""
    with WorkspaceJobLease(workspace, "cleanup"), jobs._lock, workspace.lock:
        replays_root = workspace.state_dir / "r"
        if is_link_or_junction(replays_root) or has_link_component(workspace.root, replays_root):
            raise _conflict("Папка учебных копий содержит ссылку. Очистка отменена.")
        plans = []
        if replays_root.is_dir():
            for entry in sorted(replays_root.iterdir(), key=lambda p: p.name):
                if is_link_or_junction(entry):
                    raise _conflict("В папке учебных копий обнаружена ссылка. Очистка отменена.")
                if not entry.is_dir() or not _REPLAY_DIR_RE.fullmatch(entry.name):
                    continue
                size, _, manifest = _inventory(entry)
                plans.append({
                    "replay_id": entry.name,
                    "title": _replay_label(workspace, entry),
                    "path": str(entry),
                    "bytes": size,
                    "manifest": manifest,
                })
        stamp = hashlib.sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest()
        if dry_run:
            return {"dry_run": True, "files": plans, "bytes": sum(item["bytes"] for item in plans),
                    "fingerprint": stamp}
        if fingerprint != stamp:
            raise _conflict()
        deleted, remaining = [], []
        removed_ids: set[str] = set()
        for item in plans:
            try:
                folder = Path(item["path"])
                if _inventory(folder)[2] != item["manifest"]:
                    raise _conflict()
                shutil.rmtree(folder)
                deleted.append(item)
                removed_ids.add(item["replay_id"])
            except (OSError, LearningError) as exc:
                remaining.append({**item, "error": str(exc)})
        if replays_root.is_dir() and removed_ids:
            for slot in replays_root.iterdir():
                if not _REPLAY_SLOT_RE.fullmatch(slot.name) or is_link_or_junction(slot) or not slot.is_file():
                    continue
                try:
                    data = json.loads(slot.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("replay_id") in removed_ids:
                        slot.unlink(missing_ok=True)
                except (OSError, ValueError):
                    continue
        return {"dry_run": False, "files": deleted, "remaining": remaining,
                "bytes": sum(item["bytes"] for item in deleted)}
