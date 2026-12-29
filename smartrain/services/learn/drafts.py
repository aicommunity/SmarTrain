"""Local editor recovery, separate from project files, progress and grading."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .progress import write_atomic
from .safe_paths import has_link_component
from .workspace import LearningError, LearningWorkspace


def _digest(*items: Any) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _scope(ws: LearningWorkspace, ident: str, track: str) -> str:
    key = f"{track}:{ident}"
    state = ws.load_progress()
    attempt = state["active_attempts"].get(key)
    if not attempt:
        raise LearningError("Откройте активную попытку урока.", code="draft_stale", status=409)
    folder = ws.project_dir(ident, track, attempt)
    return _digest(str(ws.root), ws.learner_profile(), track, ident, attempt, str(folder))


def _slot(ws: LearningWorkspace, scope: str, rel: str) -> Path:
    path = ws.state_dir / "drafts" / (_digest(scope, rel) + ".json")
    if has_link_component(ws.root, path):
        raise LearningError("Папка черновиков не должна содержать ссылок.")
    return path


def _record(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        base, content = data["base"], data["content"]
        if (isinstance(content, str) and re.fullmatch("[a-f0-9]{64}", base)
                and data["revision"] == _digest(path.stem, base, content)):
            return data
    except (OSError, KeyError, TypeError, ValueError):
        pass
    raise LearningError("Черновик повреждён или относится к другому файлу. "
                        f"Исходный файл не изменён. Проверьте копию {path.name} в .smartrain-learn/drafts.")


def _token(path: Path, base: str, draft: dict[str, str] | None) -> str:
    # Bind requests to both the disk version the learner saw and the draft
    # version they edited. A late write from another tab cannot replace it.
    return _digest(path.stem, base, draft["revision"] if draft else None)


@contextmanager
def _edit_lock(ws: LearningWorkspace) -> Iterator[None]:
    # A tab can be holding a reference to a replay which another tab has
    # replaced since routing. Validate and write under the same lock as replacement.
    if ws.replay_parent and ws.replay:
        from .replays import resolve
        with ws.replay_parent.lock:
            resolve(ws.replay_parent, ws.replay["replay_id"])
            with ws.lock:
                yield
    else:
        with ws.lock:
            yield


def open_file(ws: LearningWorkspace, ident: str, track: str, rel: str | None) -> dict[str, Any]:
    with _edit_lock(ws):
        info = ws.read_code(ident, track, rel)
        if not info["editable"]:
            return info
        scope = _scope(ws, ident, track)
        if not rel:
            # A crash can happen while editing a non-default file (e.g. answer.json).
            slots = {f["path"]: _slot(ws, scope, f["path"]) for f in info["files"]
                     if f["editable"] and f["exists"]}
            pending = [name for name, path in slots.items() if path.is_file()]
            if pending:
                latest = max(pending, key=lambda name: slots[name].stat().st_mtime_ns)
                if latest != info["relative_path"]:
                    info = ws.read_code(ident, track, latest)
        path = _slot(ws, scope, info["relative_path"])
        draft = _record(path)
        if draft and draft["content"] == info["content"].replace("\r\n", "\n"):
            # A save may have committed just before an unclean shutdown.
            path.unlink()
            draft = None
        base = draft["base"] if draft else info["sha256"]
        info["editor_token"] = _token(path, base, draft)
        if draft:
            info["draft"] = {"content": draft["content"], "expected_sha256": base}
        return info


def _required_field(body: dict[str, Any], key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value:
        raise LearningError("Не указаны файл, попытка или версия исходного файла.")
    return value


def change(ws: LearningWorkspace, body: dict[str, Any], action: str) -> dict[str, Any]:
    """Compare-and-swap a draft or explicitly commit it. The caller leases branch creation."""
    ident = _required_field(body, "id")
    track = _required_field(body, "track")
    rel = _required_field(body, "path")
    base = _required_field(body, "expected_sha256")
    if not re.fullmatch("[a-f0-9]{64}", base):
        raise LearningError("Не указаны файл, попытка или версия исходного файла.")
    content = "" if action == "discard" else body.get("content")
    if not isinstance(content, str):
        raise LearningError("Для черновика требуется текст.")
    with _edit_lock(ws):
        if rel not in ws.project_manifest(ident).get("editable_files", []):
            raise LearningError("Файл не разрешён для редактирования в этом уроке.")
        path = _slot(ws, _scope(ws, ident, track), rel)
        draft = _record(path)
        if body.get("editor_token") != _token(path, base, draft):
            raise LearningError("Черновик, профиль или попытка изменились в другом окне. "
                                "Скопируйте свой текст и откройте файл заново.", code="draft_stale", status=409)
        if action == "draft":
            record = {"base": base, "content": content, "revision": _digest(path.stem, base, content)}
            path.parent.mkdir(exist_ok=True)
            write_atomic(path, json.dumps(record, ensure_ascii=False))
            return {"editor_token": _token(path, base, record)}
        if action == "discard":
            path.unlink(missing_ok=True)
            return {"editor_token": _token(path, base, None)}
        if action == "branch":
            result = ws.new_attempt(ident, track, rel, content)
        elif action == "save":
            result = ws.save_code(ident, content, base, track, rel)
            result["editor_token"] = _token(path, result["sha256"], None)
        else:
            raise LearningError("Неизвестное действие редактора.")
        path.unlink(missing_ok=True)
        return result
