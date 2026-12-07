"""Atomic progress.json helpers."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from smartrain.services.learn import TRACKS


class ProgressError(RuntimeError):
    pass


def default_progress(track: str = "operator") -> dict[str, Any]:
    if track not in TRACKS:
        track = "operator"
    return {
        "schema_version": 1,
        "track": track,
        "completed": [],
        "viewed": [],
        "mastered": [],
        "practiced_skills": [],
        "mastered_skills": [],
        "hints_used": {},
        "achievements": [],
        "verified_files": {},
        "projects": {},
        "current_unit": None,
        "activity_enabled": False,
        "last_device": None,
        "updated_at": None,
    }


def load_progress(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        backup = path.with_suffix(".json.bak")
        try:
            data = json.loads(backup.read_text(encoding="utf-8"))
            save_progress(path, data, backup=False)
        except (OSError, json.JSONDecodeError):
            raise ProgressError(f"Cannot read progress at {path}: {exc}") from None
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ProgressError("Unsupported progress schema_version")
    base = default_progress()
    for key, value in base.items():
        data.setdefault(key, value if not isinstance(value, list) else list(value))
        if isinstance(value, dict):
            data.setdefault(key, dict(value))
    return data


def save_progress(path: Path, data: dict[str, Any], *, backup: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(data)
    data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temp = path.with_suffix(".json.tmp")
    if backup and path.exists():
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError:
            pass
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, path)
