"""Explicit, previewable cleanup of owned result copies; learner projects are never targets."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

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


def storage_status(workspace, jobs) -> dict:
    return {"automatic_cleanup": False,
            "results_bytes": tree_size(workspace.state_dir / "results"),
            "models_bytes": tree_size(workspace.state_dir / "assets" / "models"),
            "jobs": jobs.list_jobs(limit=50)}


def cleanup_results(workspace, jobs, job_ids, *, dry_run: bool = True) -> dict:
    if not isinstance(job_ids, list) or not job_ids or len(job_ids) > 50 or not all(isinstance(x, str) for x in job_ids):
        raise LearningError("Выберите от 1 до 50 результатов")
    with WorkspaceJobLease(workspace, "cleanup"), jobs._lock:
        progress = workspace.load_progress()
        protected = {value.get("result_id") for value in progress.get("verified_files", {}).values()}
        for attempts in progress.get("attempts", {}).values():
            for attempt in attempts:
                protected.update(attempt.get("input_job_ids") or [])
        for job in jobs._jobs.values():
            protected.update(job.get("input_job_ids") or [])
        plans = []
        allowed = (workspace.state_dir / "results").resolve()
        for job_id in dict.fromkeys(job_ids):
            job = jobs.get(job_id)
            if job_id in protected or job.get("state") in {"queued", "running"}:
                raise LearningError("Результат используется или подтверждает текущее достижение", code="artifact_in_use", status=409)
            value = (job.get("result") or {}).get("result_path")
            if not value:
                continue
            path = Path(value)
            if (has_link_component(workspace.root, path) or allowed not in path.resolve().parents
                    or not path.is_dir()):
                raise LearningError("Каталог результата недоступен для очистки")
            for current, dirs, names in os.walk(path, followlinks=False):
                if any(is_link_or_junction(Path(current) / name) for name in [*dirs, *names]):
                    raise LearningError("Ссылка в результате: очистка отменена")
            plans.append({"job_id": job_id, "path": str(path.resolve()), "bytes": tree_size(path)})
        if not dry_run:
            for item in plans:
                # Every resolved target was checked against results/ before any recursive operation.
                shutil.rmtree(item["path"])
                job = jobs.get(item["job_id"])
                job["artifacts_removed_at"] = time.time()
                jobs._write(job)
        return {"dry_run": dry_run, "files": plans, "bytes": sum(item["bytes"] for item in plans)}
