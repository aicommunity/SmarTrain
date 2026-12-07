"""Learning workspace: projects, progress, unit views."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import threading
from pathlib import Path
from typing import Any

from smartrain.services.learn import DEFAULT_LEARN_ROOT_NAME, LEARN_ROOT_ENV, TRACKS
from smartrain.services.learn.activity import ActivityJournal, make_event
from smartrain.services.learn.catalog import load_catalog, load_checks
from smartrain.services.learn.checking import STATUS_OK, STATUS_SKIPPED, check_task
from smartrain.services.learn.progress import ProgressError, default_progress, load_progress, save_progress
from smartrain.services.learn.resources import course_resource, course_resource_path


class LearningError(RuntimeError):
    pass


_HINT_RE = re.compile(r"(?ms)^##\s+Подсказки\s*\n(.*?)(?=^##\s+|\Z)")
_ASSIGN_RE = re.compile(r"(?ms)^##\s+Задание\s*\n(.*?)(?=^##\s+|\Z)")


def resolve_learn_root(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = (os.environ.get(LEARN_ROOT_ENV) or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / DEFAULT_LEARN_ROOT_NAME).resolve()


def _split_hints(source: str) -> list[str]:
    m = _HINT_RE.search(source)
    if not m:
        return []
    hints: list[str] = []
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s:
            continue
        s = re.sub(r"^\d+[\.)]\s*", "", s)
        s = re.sub(r"^[-*]\s*", "", s)
        if s:
            hints.append(s)
    return hints[:3]


def _assignment_prompt(source: str) -> str:
    m = _ASSIGN_RE.search(source)
    if not m:
        return ""
    return m.group(1).strip()


def _copy_starter(starter_rel: str, dest: Path) -> None:
    src = course_resource_path(starter_rel)
    if src.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / src.name)
        return
    if src.is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        return
    raise LearningError(f"starter not found: {starter_rel}")


class LearningWorkspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.state_dir = self.root / ".smartrain-learn"
        self.progress_path = self.state_dir / "progress.json"
        self.lock = threading.RLock()
        self._catalog_data, self.units = load_catalog()
        self.checks = load_checks()
        self.activity_journal = ActivityJournal(self.state_dir / "activity.jsonl")
        self.activity_session_id = secrets.token_urlsafe(12)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_progress()

    def _ensure_progress(self) -> None:
        if self.progress_path.exists():
            try:
                load_progress(self.progress_path)
                return
            except ProgressError:
                pass
        save_progress(self.progress_path, default_progress("operator"), backup=False)

    def load_progress(self) -> dict[str, Any]:
        try:
            return load_progress(self.progress_path)
        except ProgressError as exc:
            raise LearningError(str(exc)) from exc

    def save_progress(self, data: dict[str, Any], *, backup: bool = True) -> None:
        save_progress(self.progress_path, data, backup=backup)

    def get_unit(self, ident: str) -> dict[str, Any]:
        if ident not in self.units:
            raise LearningError(f"unknown unit {ident}")
        return self.units[ident]

    def project_dir(self, ident: str, track: str | None = None) -> Path:
        data = self.load_progress()
        track = track or data["track"]
        return self.root / "work" / track / ident

    def create_project(self, ident: str, track: str | None = None) -> Path:
        unit = self.get_unit(ident)
        data = self.load_progress()
        track = track or data["track"]
        if track not in unit["tracks"]:
            raise LearningError(f"unit {ident} not in track {track}")
        folder = self.project_dir(ident, track)
        if not folder.exists():
            _copy_starter(unit["starter"], folder)
            # Write lesson.md beside project
            lesson = course_resource(unit["source"])
            (folder / "lesson.md").write_text(lesson, encoding="utf-8")
        with self.lock:
            data = self.load_progress()
            data["track"] = track
            data["current_unit"] = ident
            if ident not in data["viewed"]:
                data["viewed"].append(ident)
            key = f"{track}:{ident}"
            data.setdefault("projects", {})[key] = {"path": str(folder)}
            self.save_progress(data)
        return folder

    def set_track(self, track: str) -> dict[str, Any]:
        if track not in TRACKS:
            raise LearningError("track must be operator or engineer")
        with self.lock:
            data = self.load_progress()
            data["track"] = track
            self.save_progress(data)
            self._activity("route_changed", track=track)
            return data

    def list_units(self, track: str | None = None) -> list[dict[str, Any]]:
        data = self.load_progress()
        track = track or data["track"]
        completed = set(data["completed"])
        mastered = set(data["mastered"])
        result = []
        for unit in self.units.values():
            if track not in unit["tracks"]:
                continue
            result.append(
                {
                    "id": unit["id"],
                    "title": unit["title"],
                    "category": unit["category"],
                    "duration_minutes": unit.get("duration_minutes"),
                    "completed": unit["id"] in completed,
                    "mastered": unit["id"] in mastered,
                    "intro": unit.get(f"{track}_intro") or "",
                }
            )
        return result

    def next_unit(self, track: str | None = None) -> dict[str, Any] | None:
        for unit in self.list_units(track):
            if not unit["mastered"]:
                return unit
        return None

    def unit_view(self, ident: str, track: str | None = None) -> dict[str, Any]:
        unit = self.get_unit(ident)
        data = self.load_progress()
        track = track or data["track"]
        source = course_resource(unit["source"])
        hints = unit.get("hints") or _split_hints(source)
        used = int((data.get("hints_used") or {}).get(ident) or 0)
        in_transfer = ident in data["completed"] and ident not in data["mastered"] and bool(unit.get("transfer_task"))
        task_id = unit.get("transfer_task") if in_transfer else unit.get("task")
        if unit.get("check_level") == "transfer":
            task_id = unit.get("task")
            in_transfer = True
        return {
            "id": ident,
            "title": unit["title"],
            "category": unit["category"],
            "track": track,
            "intro": unit.get(f"{track}_intro") or "",
            "objective": unit.get("objective"),
            "markdown": source,
            "assignment": _assignment_prompt(source),
            "hints_total": len(hints),
            "hints_revealed": used,
            "hint": hints[used - 1] if 0 < used <= len(hints) else None,
            "task_id": task_id,
            "in_transfer": in_transfer,
            "transfer_prompt": unit.get("transfer_prompt"),
            "completed": ident in data["completed"],
            "mastered": ident in data["mastered"],
            "project_dir": str(self.project_dir(ident, track)),
        }

    def reveal_hint(self, ident: str | None = None) -> dict[str, Any]:
        data = self.load_progress()
        ident = ident or data.get("current_unit")
        if not ident:
            raise LearningError("no current unit")
        view = self.unit_view(ident)
        source = course_resource(self.get_unit(ident)["source"])
        hints = self.get_unit(ident).get("hints") or _split_hints(source)
        with self.lock:
            data = self.load_progress()
            used = int((data.get("hints_used") or {}).get(ident) or 0)
            if used >= len(hints):
                return {"hint": None, "hints_revealed": used, "hints_total": len(hints), "done": True}
            used += 1
            data.setdefault("hints_used", {})[ident] = used
            self.save_progress(data)
            self._activity("hint_used", track=data["track"], unit_id=ident, hint_index=used)
        return {"hint": hints[used - 1], "hints_revealed": used, "hints_total": len(hints), "done": used >= len(hints)}

    def read_code(self, ident: str, track: str | None = None, rel: str = "main.py") -> dict[str, Any]:
        folder = self.create_project(ident, track)
        # Prefer main.py, else train.py, else first py
        path = folder / rel
        if not path.is_file():
            for candidate in ("main.py", "train.py", "fix.py", "predict.py", "export.py", "run.py"):
                if (folder / candidate).is_file():
                    path = folder / candidate
                    break
        if not path.is_file():
            # smartrain units may only have README / shell notes
            readme = folder / "README.md"
            content = readme.read_text(encoding="utf-8") if readme.is_file() else ""
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            return {"path": str(readme if readme.is_file() else path), "content": content, "sha256": digest, "editable": False}
        content = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return {"path": str(path), "content": content, "sha256": digest, "editable": True}

    def save_code(self, ident: str, content: str, sha256: str, track: str | None = None, rel: str | None = None) -> dict[str, Any]:
        info = self.read_code(ident, track, rel or "main.py")
        if not info.get("editable"):
            raise LearningError("this unit has no editable script")
        path = Path(info["path"])
        current = path.read_text(encoding="utf-8")
        current_hash = hashlib.sha256(current.encode("utf-8")).hexdigest()
        if current_hash != sha256:
            raise LearningError("save conflict: file changed on disk")
        path.write_text(content, encoding="utf-8")
        new_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return {"path": str(path), "sha256": new_hash}

    def run_check(self, task_id: str | None = None, *, device: str | None = None) -> dict[str, Any]:
        data = self.load_progress()
        ident = data.get("current_unit")
        if not ident:
            raise LearningError("no current unit; run start first")
        unit = self.get_unit(ident)
        view = self.unit_view(ident)
        task_id = task_id or view["task_id"]
        if not task_id:
            raise LearningError("unit has no task")
        folder = self.create_project(ident)
        result = check_task(task_id, folder, device=device)
        level = "transfer" if view["in_transfer"] or unit.get("check_level") == "transfer" else "practice"
        with self.lock:
            data = self.load_progress()
            data["last_device"] = result.get("device")
            if result.get("status") == STATUS_OK:
                key = f"{data['track']}:{ident}"
                data.setdefault("verified_files", {})[key] = {
                    "task_id": task_id,
                    "unit_version": unit.get("version", 1),
                }
                skills = list(unit.get("skills") or [])
                if level == "practice":
                    if ident not in data["completed"]:
                        data["completed"].append(ident)
                    for skill in skills:
                        if skill not in data["practiced_skills"]:
                            data["practiced_skills"].append(skill)
                    if not unit.get("transfer_task") and unit.get("check_level") != "transfer":
                        if ident not in data["mastered"]:
                            data["mastered"].append(ident)
                        for skill in skills:
                            if skill not in data["mastered_skills"]:
                                data["mastered_skills"].append(skill)
                if level == "transfer" or (
                    level == "practice" and unit.get("check_level") == "transfer" and result.get("status") == STATUS_OK
                ):
                    if ident not in data["completed"]:
                        data["completed"].append(ident)
                    if ident not in data["mastered"]:
                        data["mastered"].append(ident)
                    for skill in skills:
                        if skill not in data["mastered_skills"]:
                            data["mastered_skills"].append(skill)
                        if skill not in data["practiced_skills"]:
                            data["practiced_skills"].append(skill)
                self.save_progress(data)
            elif result.get("status") == STATUS_SKIPPED:
                data["last_device"] = result.get("device")
                self.save_progress(data)
            self._activity(
                "check_result",
                track=data["track"],
                unit_id=ident,
                task_id=task_id,
                level=level,
                passed=bool(result.get("ok")),
            )
        result["unit_id"] = ident
        result["level"] = level
        return result

    def status(self) -> dict[str, Any]:
        data = self.load_progress()
        nxt = self.next_unit()
        return {
            "root": str(self.root),
            "track": data["track"],
            "completed": len(data["completed"]),
            "mastered": len(data["mastered"]),
            "total": len([u for u in self.units.values() if data["track"] in u["tracks"]]),
            "current_unit": data.get("current_unit"),
            "next_unit": nxt,
            "last_device": data.get("last_device"),
        }

    def doctor(self) -> dict[str, Any]:
        from smartrain.services.learn.device_policy import doctor_device_report

        ultra = None
        try:
            import ultralytics

            ultra = getattr(ultralytics, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            ultra = f"error: {exc}"
        problems = []
        from smartrain.services.learn.catalog import validate_catalog_integrity

        problems.extend(validate_catalog_integrity())
        return {
            "python": sys_version(),
            "smartrain_learn_root": str(self.root),
            "ultralytics": ultra,
            "device": doctor_device_report(),
            "catalog_problems": problems,
            "ok": not problems,
        }

    def _activity(self, event: str, **fields: Any) -> None:
        data = self.load_progress()
        if not data.get("activity_enabled"):
            return
        try:
            self.activity_journal.append(make_event(event, self.activity_session_id, **fields))
        except ValueError:
            return


def sys_version() -> str:
    import sys

    return sys.version.replace("\n", " ")
