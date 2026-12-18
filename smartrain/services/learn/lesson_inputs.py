"""Explicitly selected, hash-checked checkpoints shared between learning exercises."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from smartrain.services.learn.demo_dataset import GENERATOR_VERSION
from smartrain.services.learn.jobs import WorkspaceJobLease
from smartrain.services.learn.model_validation import verify
from smartrain.services.learn.safe_paths import has_link_component
from smartrain.services.learn.workspace import LearningError


def selected_checkpoint(root: Path, fallback: Path) -> Path:
    receipt = root / "inputs/checkpoint.json"
    if not receipt.is_file():
        return fallback
    info = json.loads(receipt.read_text(encoding="utf-8"))
    path = root / "inputs/checkpoint.pt"
    if (info.get("generator_version") != GENERATOR_VERSION or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != info.get("sha256")):
        raise ValueError("Выбранный checkpoint изменён или относится к другой версии данных")
    return path


def checkpoint_options(workspace, jobs, unit_id: str, track: str) -> list[dict]:
    unit = workspace.get_unit(unit_id)
    if unit_id not in {"ult_03_val", "ult_04_predict", "ult_05_export"} or track not in unit["tracks"]:
        return []
    result: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = jobs.list_jobs(unit_id="ult_02_train", track=track, state="passed", limit=50, offset=offset)
        if not page:
            break
        for job in page:
            root = Path((job.get("result") or {}).get("result_path") or "")
            path = root / "runs/detect/learn_train/weights/best.pt"
            manifest = root / "dataset/dataset_manifest.json"
            allowed = (workspace.state_dir / "results").resolve()
            if (not path.is_file() or not manifest.is_file() or has_link_component(workspace.root, path)
                    or allowed not in path.resolve().parents):
                continue
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data.get("generator_version") != GENERATOR_VERSION or data.get("class_names") != ["helmet", "vest"]:
                continue
            if len(result) >= 50:
                return result
            result.append({"job_id": job["job_id"], "attempt_id": job.get("attempt_id"),
                           "created_at": job.get("created_at"), "parameters": job.get("execution_profile"),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "generator_version": GENERATOR_VERSION})
        offset += len(page)
    return result


def bind_checkpoint(workspace, jobs, unit_id: str, track: str, source_job_id: str) -> dict:
    with WorkspaceJobLease(workspace, "select-checkpoint"):
        options = checkpoint_options(workspace, jobs, unit_id, track)
        chosen = next((option for option in options if option["job_id"] == source_job_id), None)
        if chosen is None:
            raise LearningError("Нет совместимого checkpoint этого урока и маршрута")
        source_job = jobs.get(source_job_id)
        source = Path(source_job["result"]["result_path"]) / "runs/detect/learn_train/weights/best.pt"
        target = workspace.create_project(unit_id, track)
        context: dict[str, Any] = {}
        ok, detail = verify("checkpoint", target, {"weights": str(source), "classes": ["helmet", "vest"]}, context)
        if not ok or context["independent_validations"][0].get("class_count") != 2:
            raise LearningError(detail)
        inputs = workspace._project_file(target, "inputs")
        inputs.mkdir(exist_ok=True)
        shutil.copy2(source, inputs / "checkpoint.pt")
        (inputs / "checkpoint.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
        with workspace.lock:
            progress = workspace.load_progress()
            active = progress["active_attempts"][f"{track}:{unit_id}"]
            for attempt in progress["attempts"][f"{track}:{unit_id}"]:
                if attempt["id"] == active:
                    attempt["input_job_ids"] = [source_job_id]
            workspace.save_progress(progress)
        return chosen
