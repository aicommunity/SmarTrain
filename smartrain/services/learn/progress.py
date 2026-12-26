"""Atomic, route-specific progress.json helpers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from smartrain.services.learn import TRACKS
from smartrain.services.learn.state_lock import StateLock


class ProgressError(RuntimeError):
    pass


TRACK_STATE_FIELDS = (
    "completed",
    "viewed",
    "mastered",
    "practiced_skills",
    "mastered_skills",
    "hints_used",
    "achievements",
    "current_unit",
)


def default_track_progress() -> dict[str, Any]:
    return {
        "completed": [],
        "viewed": [],
        "mastered": [],
        "practiced_skills": [],
        "mastered_skills": [],
        "hints_used": {},
        "achievements": [],
        "current_unit": None,
    }


def _sync_active_fields(data: dict[str, Any]) -> None:
    """Expose the selected route at top level for existing CLI/API consumers."""
    track = data.get("track", "operator")
    if track not in TRACKS:
        track = "operator"
        data["track"] = track
    tracks = data.setdefault("tracks", {})
    for name in TRACKS:
        state = tracks.setdefault(name, default_track_progress())
        defaults = default_track_progress()
        for field in TRACK_STATE_FIELDS:
            state.setdefault(field, defaults[field])
    active = tracks[track]
    for field in TRACK_STATE_FIELDS:
        data[field] = active[field]


def _migrate_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Move legacy global progress to a route without granting it speculatively."""
    migrated = dict(data)
    active_track = data.get("track", "operator")
    if active_track not in TRACKS:
        active_track = "operator"

    route_states = {track: default_track_progress() for track in TRACKS}
    verified = data.get("verified_files") or {}

    def evidence_tracks(unit_id: str) -> list[str]:
        routes = [track for track in TRACKS if f"{track}:{unit_id}" in verified]
        return routes or [active_track]

    for field in ("completed", "mastered"):
        for unit_id in data.get(field) or []:
            for track in evidence_tracks(str(unit_id)):
                if unit_id not in route_states[track][field]:
                    route_states[track][field].append(unit_id)

    # Legacy viewing, hint use, and skill records did not retain their route.
    # Keep them only in the route selected when the v1 file was last written.
    for field in ("viewed", "practiced_skills", "mastered_skills", "achievements"):
        route_states[active_track][field] = list(data.get(field) or [])
    route_states[active_track]["hints_used"] = dict(data.get("hints_used") or {})
    route_states[active_track]["current_unit"] = data.get("current_unit")

    migrated["schema_version"] = 2
    migrated["track"] = active_track
    migrated["tracks"] = route_states
    migrated.setdefault("verified_files", {})
    migrated.setdefault("projects", {})
    migrated.setdefault("activity_enabled", False)
    migrated.setdefault("last_device", None)
    migrated.setdefault("updated_at", None)
    _sync_active_fields(migrated)
    return migrated


def _migrate_v2(data: dict[str, Any]) -> dict[str, Any]:
    migrated = dict(data)
    attempts: dict[str, list[dict[str, Any]]] = {}
    active_attempts: dict[str, str] = {}
    for key, project in (data.get("projects") or {}).items():
        if not isinstance(project, dict) or not project.get("path"):
            continue
        attempt_id = f"{key}:attempt-1"
        attempts[key] = [{"id": attempt_id, "path": str(project["path"]),
                          "created_at": project.get("created_at") or data.get("updated_at")}]
        active_attempts[key] = attempt_id
    migrated["attempts"] = attempts
    migrated["active_attempts"] = active_attempts
    migrated["schema_version"] = 3
    _sync_active_fields(migrated)
    return migrated


def default_progress(track: str = "operator") -> dict[str, Any]:
    if track not in TRACKS:
        track = "operator"
    data: dict[str, Any] = {
        "schema_version": 3,
        "programme_revision": 2,
        "programme_history": {},
        "track": track,
        "tracks": {name: default_track_progress() for name in TRACKS},
        "verified_files": {},
        "projects": {},
        "attempts": {},
        "active_attempts": {},
        "quiz_history": {},
        "self_checks": {},
        "activity_enabled": False,
        "last_device": None,
        "updated_at": None,
    }
    _sync_active_fields(data)
    return data


def _normalize(data: dict[str, Any]) -> dict[str, Any]:
    version = data.get("schema_version")
    if version == 1:
        data = _migrate_v1(data)
        version = 2
    if version == 2:
        data = _migrate_v2(data)
        version = 3
    if version != 3:
        raise ProgressError("Unsupported progress schema_version")

    normalized = dict(data)
    normalized.setdefault("requirements_schema", 1)
    normalized.setdefault("requirements", {})
    normalized.setdefault("track", "operator")
    normalized.setdefault("verified_files", {})
    normalized.setdefault("projects", {})
    normalized.setdefault("attempts", {})
    normalized.setdefault("active_attempts", {})
    normalized.setdefault("quiz_history", {})
    normalized.setdefault("self_checks", {})
    normalized.setdefault("activity_enabled", False)
    normalized.setdefault("last_device", None)
    normalized.setdefault("updated_at", None)
    _sync_active_fields(normalized)
    return normalized


def load_progress(path: Path, *, persist_migration: bool = True) -> dict[str, Any]:
    with StateLock(path.with_name("progress.lock")):
        return _load_progress(path, persist_migration=persist_migration)


def _load_progress(path: Path, *, persist_migration: bool = True) -> dict[str, Any]:
    migrated = False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        backup = path.with_suffix(".json.bak")
        try:
            data = json.loads(backup.read_text(encoding="utf-8"))
            save_progress(path, _normalize(data), backup=False)
        except (OSError, json.JSONDecodeError, ProgressError):
            raise ProgressError(f"Cannot read progress at {path}: {exc}") from None

    if not isinstance(data, dict):
        raise ProgressError("Progress file must contain a JSON object")
    migrated = data.get("schema_version") in {1, 2} or "requirements_schema" not in data
    normalized = _normalize(data)
    if migrated and persist_migration:
        # Preserve the previous state in .bak before committing the new schema.
        save_progress(path, normalized, backup=True)
    return normalized


def save_progress(path: Path, data: dict[str, Any], *, backup: bool = True) -> None:
    with StateLock(path.with_name("progress.lock")):
        _save_progress(path, data, backup=backup)


def _save_progress(path: Path, data: dict[str, Any], *, backup: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _normalize(data)
    data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if backup and path.exists():
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError:
            pass
    write_atomic(path, payload)


def write_atomic(path: Path, payload: str) -> None:
    """Replace a complete local state file under the caller's lock."""
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.stem}-", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
