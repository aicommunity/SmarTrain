"""Non-credit practice. Each replay has its own files, progress store and job history."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from . import replay_inputs
from .jobs import WorkspaceJobLease
from .progress import write_atomic
from .result_layout import REPLAY_ID_LENGTH
from .safe_paths import has_link_component
from .workspace import LearningError, LearningWorkspace

PHASES = ("practice", "transfer")
_REPLAY_ID_RE = re.compile(r"[0-9a-f]{8,16}")


def _conflict() -> LearningError:
    return LearningError("Попытка или учебная копия изменилась. Откройте урок заново.",
                         code="replay_stale", status=409)


def _read(ws: LearningWorkspace, path: Path) -> dict[str, Any]:
    if has_link_component(ws.root, path):
        raise _conflict()
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _conflict() from exc
    if not isinstance(item, dict):
        raise _conflict()
    return item


def _key(ws: LearningWorkspace, ident: str, track: str, phase: str, data: dict) -> dict[str, Any]:
    unit = ws.get_unit(ident)
    if phase not in PHASES or track not in unit["tracks"] or not unit.get("transfer_task"):
        raise LearningError("Повтор доступен для уроков с двумя заданиями.")
    task = unit["task" if phase == "practice" else "transfer_task"]
    return dict(id=ident, track=track, phase=phase, attempt_id=data["active_attempts"].get(f"{track}:{ident}"),
                reset=data.get("reset_at", 0),
                unit_version=unit.get("version", 1), task=task, check_version=ws.checks[task].get("version", 1))


def _slot(ws: LearningWorkspace, key: dict) -> Path:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return ws.state_dir / "r" / (digest + ".json")


def _existing(ws: LearningWorkspace, key: dict) -> str | None:
    slot = _slot(ws, key)
    if not slot.exists():
        return None
    rid = _read(ws, slot).get("replay_id")
    if not isinstance(rid, str) or not _REPLAY_ID_RE.fullmatch(rid):
        raise _conflict()
    return rid


def resolve(ws: LearningWorkspace, rid: str) -> tuple[Path, dict]:
    if not isinstance(rid, str) or not _REPLAY_ID_RE.fullmatch(rid):
        raise _conflict()
    root = ws.state_dir / "r" / rid
    meta = _read(ws, root / "context.json")
    if not all(isinstance(meta.get(k), str) for k in ("id", "track", "phase")):
        raise _conflict()
    key = _key(ws, meta.get("id", ""), meta.get("track", ""), meta.get("phase", ""), ws.load_progress())
    if (any(meta.get(k) != v for k, v in key.items()) or not key["attempt_id"]
            or _existing(ws, key) != rid or meta.get("replay_id") != rid
            or has_link_component(ws.root, root / "p") or not (root / "p").is_dir()
            or has_link_component(ws.root, root / ".smartrain-learn" / "progress.json")
            or not (root / ".smartrain-learn" / "progress.json").is_file()):
        raise _conflict()
    return root, meta


def _previous(ws: LearningWorkspace, key: dict, data: dict, earned: dict) -> dict | None:
    if key["phase"] != "transfer":
        return None
    prior = _key(ws, key["id"], key["track"], "practice", data)
    rid = _existing(ws, prior)
    if not rid:
        return None
    root, _ = resolve(ws, rid)
    path = root / ".smartrain-learn" / "passed.json"
    if not path.is_file():
        return None
    receipt = _read(ws, path)
    return {**earned, "practice": dict(receipt, source="replay", source_root=root)}


def describe(ws: LearningWorkspace, view: dict) -> dict:
    """Cheap navigation data. Verify potentially large archives only on request."""
    data = ws.load_progress()
    result = {}
    for phase in PHASES:
        key = _key(ws, view["id"], view["track"], phase, data)
        receipt = view["requirements"]["earned"].get(phase)
        rid = None
        if receipt:
            try:
                rid = _existing(ws, key)
                if rid:
                    resolve(ws, rid)
            except LearningError:
                rid = None  # A damaged replay must not prevent opening the original lesson.
        result[phase] = dict(earned=bool(receipt), job_id=(receipt or {}).get("job_id"),
                             replay_id=rid, attempt_id=key["attempt_id"])
    return result


def _copy_models(ws: LearningWorkspace, target: LearningWorkspace, unit: dict) -> None:
    from smartrain.core.training.managed_model_resolver import verified_cached_model

    for name in unit.get("requires_models") or []:
        cached = verified_cached_model(name, ws.root)
        if cached is not None:
            dest = target.state_dir / "assets" / "models" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, dest)


def review(ws: LearningWorkspace, body: dict) -> dict:
    """Only show the accepted phase of this attempt, including checks issued by the CLI."""
    ident, track, phase = (body.get(k, "") for k in ("id", "track", "phase"))
    if not all(isinstance(s, str) for s in (ident, track, phase)):
        raise _conflict()
    with ws.lock:
        data = ws.load_progress()
        key = _key(ws, ident, track, phase, data)
        if not key["attempt_id"] or key["attempt_id"] != body.get("attempt_id"):
            raise _conflict()
        unit = ws.get_unit(ident)
        receipt = ws._requirements(unit, data, f"{track}:{ident}", track)["earned"].get(phase)
        if not receipt or receipt["job_id"] != body.get("job_id"):
            raise _conflict()
        folder, job = replay_inputs.saved_result(ws.root, receipt["job_id"])
        if (job.get("unit_id") != ident or job.get("track") != track or job.get("phase") != phase
                or job.get("task_id") != key["task"] or not job.get("ok") or job.get("skipped")
                or job.get("stale") or job.get("attempt_id") != receipt.get("source_attempt")):
            raise _conflict()
        if body.get("open") is True:
            return ws.open_folder(folder)
        return {"message": job.get("success") or "Задание выполнено.", "job_id": receipt["job_id"]}


def open_workspace(ws: LearningWorkspace, rid: str) -> LearningWorkspace:
    root, meta = resolve(ws, rid)
    child = LearningWorkspace(root)
    child.replay = meta
    child.replay_parent = ws
    if child.project_dir(meta["id"], meta["track"]) != root / "p":
        raise _conflict()
    return child


def manage(ws: LearningWorkspace, body: dict) -> dict:
    """Preview, create, or explicitly replace a replay with compare-and-swap protection."""
    from .storage import _inventory

    ident, track, phase = (body.get(k, "") for k in ("id", "track", "phase"))
    if not all(isinstance(s, str) for s in (ident, track, phase)):
        raise _conflict()
    with WorkspaceJobLease(ws, "replay"), ws.lock:
        data = ws.load_progress()
        key = _key(ws, ident, track, phase, data)
        if not key["attempt_id"] or key["attempt_id"] != body.get("attempt_id"):
            raise _conflict()
        unit = ws.get_unit(ident)
        earned = ws._requirements(unit, data, f"{track}:{ident}", track)["earned"]
        if phase not in earned:
            raise LearningError("Сначала выполните это задание в основной попытке.", status=409)
        try:
            old_id = _existing(ws, key)
            old = resolve(ws, old_id)[0] if old_id else None
            inventory = _inventory(old) if old else None
        except (LearningError, OSError):
            # Never remove an unverified directory. A fresh copy will replace
            # only its reference, leaving any recoverable files intact.
            old_id, old, inventory = None, None, None
        try:
            previous = _previous(ws, key, data, earned)
        except LearningError:
            previous = None
        args = (ws, unit, track, key["attempt_id"], phase)
        if body.get("preview") is True:
            options = replay_inputs.availability(*args, earned)
            if previous:
                options["previous"] = replay_inputs.availability(*args, previous)["starter"]
            return dict(options=options, replay_id=old_id, fingerprint=inventory[2] if inventory else None,
                        size=inventory[0] if inventory else 0)
        if old and (body.get("replace_id") != old_id or not inventory
                    or body.get("fingerprint") != inventory[2]):
            raise _conflict()
        if body.get("replace_id") and not old:
            raise _conflict()
        mode = body.get("mode")
        if mode not in ("starter", "solution", "previous") or (mode == "previous" and not previous):
            raise LearningError("Выберите основу учебной копии.")
        source = previous if mode == "previous" and previous else earned
        slot = _slot(ws, key)
        while True:
            rid = secrets.token_hex(REPLAY_ID_LENGTH // 2)
            root = slot.parent / rid
            if not root.exists():
                break
        if has_link_component(ws.root, root):
            raise _conflict()
        root.mkdir(parents=True)
        try:
            child = LearningWorkspace(root)
            replay_inputs.prepare(*args, source, "starter" if mode == "previous" else mode, root / "p")
            _copy_models(ws, child, unit)
            local = child.load_progress()
            lesson = f"{track}:{ident}"
            local["attempts"][lesson] = [dict(id=rid, path="p", created_at=time.time(),
                                               unit_version=key["unit_version"])]
            local["active_attempts"][lesson] = rid
            child.save_progress(local)
            child.create_project(ident, track)
            origin = source["practice" if phase == "transfer" and mode != "solution" else phase]
            meta = dict(key, replay_id=rid, mode=mode, source_job=origin.get("job_id"))
            write_atomic(root / "context.json", json.dumps(meta, ensure_ascii=False))
            if old and _inventory(old) != inventory:
                raise _conflict()
            write_atomic(slot, json.dumps({"replay_id": rid}))
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise
        if old:
            # Only the previous replay, after explicit confirmation and a successful commit.
            shutil.rmtree(old, ignore_errors=True)
        return {"replay_id": rid}
