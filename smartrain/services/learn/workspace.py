"""Learning workspace: projects, progress, unit views."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from smartrain.core.training.course_reference_model import reference_summary
from smartrain.services.learn import DEFAULT_LEARN_ROOT_NAME, LEARN_ROOT_ENV, TRACKS
from smartrain.services.learn.activity import ActivityJournal, make_event
from smartrain.services.learn.catalog import load_catalog, load_checks, load_glossary
from smartrain.services.learn.checking import STATUS_OK, STATUS_SKIPPED, _evaluate_quiz, check_task
from smartrain.services.learn.edit_targets import edit_targets
from smartrain.services.learn.lesson_markup import glossary_refs
from smartrain.services.learn.progress import (
    ProgressError,
    default_progress,
    load_progress,
    save_progress,
    write_atomic,
)
from smartrain.services.learn.resources import course_resource, course_resource_path
from smartrain.services.learn.result_layout import (
    REPLAY_RESULTS_DIRNAME,
    RESULT_PROJECT_DIRNAME,
    new_result_dir,
    path_budget,
)
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction, manifest_glob
from smartrain.services.learn.state_lock import StateLock

from . import credits


class LearningError(RuntimeError):
    def __init__(self, message: str, *, code: str = "invalid_request", status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status



class LearningConflict(LearningError):
    def __init__(self, path: str, expected: str, current: str, content: str) -> None:
        super().__init__(f"Файл {path} изменился на диске. Выберите: загрузить его или сохранить черновик новой попыткой.")
        self.path = path
        self.expected_sha256 = expected
        self.current_sha256 = current
        self.disk_content = content


_HINT_RE = re.compile(r"(?ms)^##\s+Подсказки\s*\n(.*?)(?=^##\s+|\Z)")
_ASSIGN_RE = re.compile(r"(?ms)^##\s+(?:Задание|Практика)\s*\n(.*?)(?=^##\s+|\Z)")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative(value: str) -> Path:
    normalized = value.replace("\\", "/")
    path = Path(normalized)
    if not normalized or path.is_absolute() or path.drive or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise LearningError("Недопустимый путь файла проекта")
    return path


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
    # Navigation callouts belong to the reading pane only.
    return re.sub(r"(?m)^> \[!ACTION\].*\n(?:>.*\n?)*", "", m.group(1)).strip()


# The ult_01 transfer asks the learner to label one object by hand: the vest on this test frame
# is removed from its label file, and the assignment gives its pixel box instead.
ULT01_TRANSFER_FRAME = "test/labels/test_8.txt"
ULT01_TRANSFER_CLASS_ID = 1


def _hide_transfer_label(dataset: Path) -> None:
    label = dataset / ULT01_TRANSFER_FRAME
    rows = label.read_text(encoding="utf-8").splitlines()
    kept = [row for row in rows if row.split()[:1] != [str(ULT01_TRANSFER_CLASS_ID)]]
    if len(kept) != len(rows) - 1:
        raise LearningError("Учебный кадр для переноса ult_01 должен содержать ровно один жилет")
    label.write_text("".join(f"{row}\n" for row in kept), encoding="utf-8")
    manifest_path = dataset / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel = label.relative_to(dataset).as_posix()
    for record in manifest.get("files") or []:
        if record.get("label") == rel:
            record["label_sha256"] = hashlib.sha256(label.read_bytes()).hexdigest()
    names = manifest.get("class_names") or []
    counts = (manifest.get("class_counts") or {}).get("test") or {}
    if ULT01_TRANSFER_CLASS_ID < len(names) and counts.get(names[ULT01_TRANSFER_CLASS_ID]):
        counts[names[ULT01_TRANSFER_CLASS_ID]] -= 1
    manifest["unlabeled_for_exercise"] = [rel]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")


def _copy_starter(starter_rel: str, dest: Path) -> None:
    src = course_resource_path(starter_rel)
    if src.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / src.name)
        return
    if src.is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if src.name in {"real_01_audit", "own_01_data", "own_03_defend"}:
            from .applied_data import prepare
            prepare(dest, src.name)
        if starter_rel.replace("\\", "/").endswith("starters/ult_01_dataset"):
            from smartrain.services.learn.demo_dataset import write_yolo_split_dataset

            # The anatomy lesson reads files, it does not train: the small CPU-profile set is enough and
            # an explicit profile avoids importing torch to probe the device (≈ 9 s on the first open).
            write_yolo_split_dataset(dest, name="dataset", profile="cpu")
            _hide_transfer_label(dest / "dataset")
            shutil.copyfile(src / "dataset/data.yaml", dest / "dataset/data.yaml")
        return
    raise LearningError(f"starter not found: {starter_rel}")


# Normalized hashes of unedited scripts shipped in PyPI and Windows Lite 0.0.9.
_LEGACY_STARTERS = {
    "st_05_analyze": [
        "setup_and_analyze.py",
        "443b5c3ada751f2f4fa3a29a1a0e4829878420a860e6d527dcf2b784b53f7130",
        "68d053f557f9a7d19930c685bfa249302e51c72d9072ff2cdbb24b01b268121b",
        "f3d2932fda817b182ef6d67befc71017625c2a37e24585bbd58701df4a4bb7c0"
    ],
    "st_06_test_registry": [
        "setup_and_test.py",
        "27fc8f5cee738a835a1c88c48a97e13dd0268ecc3abe0d9bf4f0d3b07f8e7a44",
        "5d06ed3f7c80681de0b59abaf8438edf9348c19cbf9167c153f1eda27caced37",
        "6634c5f6feea9d8b6f0884baafbb6e0ca3bf5f2c95b880a53fde927d54523dda"
    ],
    "ult_05_export": [
        "export.py",
        "46b1ff3874d813b37ca102f832ddd82347a0cfa4d3f5dbe0a540b96ade91fb3e",
        "de070d349356b396bf8e60a161aa6ded38167835fbe9a31b935a0efd3bba8f08",
        "47da7b26037b13efb4568d5c9b7c281e634ae5995707f6db120c2ca059017987"
    ],
    "ult_02_train": [
        "train.py",
        "ce168d180e0bc834acac5e6e64ab2e44ed7201bf9f9f20a47fd2f398d9fc76e7"
    ],
    "ult_03_val": [
        "val.py",
        "b736359ca552a0d280bbdb187d0edd12e1a10b82fbeb61cbe08d87f1381321ee"
    ],
    "ult_04_predict": [
        "predict.py",
        "11c94e6bf38000cf42239153c19ed19f40d1050ea14cacad38940e274c5bdd6f"
    ],
    "st_04_train_cli": [
        "setup_and_train.py",
        "91f4d291df9ae8fd21a87cec66ee356dc8e2631e26cea6b33d00c694f8e25263"
    ],
    "lab_02_knobs": [
        "compare_knobs.py",
        "dd83552e1d457ed1a84e37f6590ae410d45e44d9b66d33f2808663fba0883495"
    ],
    "project_capstone": [
        "train_capstone.py",
        "759de56553d32e4fb991c4ca4ae39b20de1778e9bfcc89c24b005f96a6002c03"
    ]
}


class LearningWorkspace:
    def __init__(self, root: str | Path) -> None:
        self.replay: dict[str, Any] | None = None
        self.replay_parent: LearningWorkspace | None = None
        self.root = Path(root).expanduser().resolve()
        self.state_dir = self.root / ".smartrain-learn"
        self.progress_path = self.state_dir / "progress.json"
        self.lock = StateLock(self.state_dir / "progress.lock")
        self._catalog_data, self.units = load_catalog()
        self.checks = load_checks()
        self.activity_journal = ActivityJournal(self.state_dir / "activity.jsonl")
        self.activity_session_id = secrets.token_urlsafe(12)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self._ensure_progress()

    @property
    def results_dir(self) -> Path:
        """Keep replay check copies under a short root so st_06 fits Windows MAX_PATH."""
        if self.replay is not None:
            return self.root / REPLAY_RESULTS_DIRNAME
        return self.state_dir / "results"

    def _ensure_progress(self) -> None:
        if self.progress_path.exists():
            # A damaged progress file is a recoverable error, not permission to erase history.
            try:
                # Defer the older schema rewrite until the exact pre-upgrade
                # bytes have been preserved, including a direct 0.0.13 move.
                data = load_progress(self.progress_path, persist_migration=False)
                if "programme_revision" not in data:
                    from .programme import upgrade_programme
                    backup = self.state_dir / ("progress-before-edition-" + uuid.uuid4().hex + ".json")
                    shutil.copyfile(self.progress_path, backup)
                    upgrade_programme(self, data)
                    self.save_progress(data)
                self._invalidate_updated_quizzes(data)
            except ProgressError as exc:
                raise LearningError(str(exc)) from exc
            return
        save_progress(self.progress_path, default_progress("operator"), backup=False)

    def _invalidate_updated_quizzes(self, data: dict) -> None:
        """Keep old receipts as history, but remove credit for superseded mandatory tests."""
        changed = False
        for track, state in data["tracks"].items():
            invalid = set()
            for uid in set(state["completed"] + state["mastered"]):
                unit = self.units.get(uid)
                if not unit or unit["project"]["interaction"] != "quiz":
                    continue
                key = f"{track}:{uid}"
                check = self.checks[unit["task"]]
                receipt = data["verified_files"].get(key, {})
                from .programme import QUIZ_EDITIONS
                if receipt and (not QUIZ_EDITIONS.get(uid, 1) <= receipt.get("editorial_version", 1) <= check.get("editorial_version", 1)
                                or receipt.get("check_version", 1) != check.get("version", 1)
                                or receipt.get("unit_version") != unit.get("version", 1)):
                    invalid.add(uid)
                    data.setdefault("superseded_quizzes", {})[key] = data["verified_files"].pop(key)
                    data["quiz_history"].pop(key, None)
            if invalid:
                changed = True
                for field, skills in (("completed", "practiced_skills"), ("mastered", "mastered_skills")):
                    state[field] = [uid for uid in state[field] if uid not in invalid]
                    retained = {s for uid in state[field] for s in self.units.get(uid, {}).get("skills", [])}
                    lost = {s for uid in invalid for s in self.units[uid].get("skills", [])} - retained
                    state[skills] = [s for s in state[skills] if s not in lost]
        if changed:
            self.save_progress(data)

    @staticmethod
    def _profile(data: dict[str, Any]) -> dict[str, str]:
        name, email = data.get("name"), data.get("email", "")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80 or not name.isprintable():
            raise LearningError("Введите имя длиной до 80 символов.")
        if not isinstance(email, str) or len(email.strip()) > 120 or not email.isprintable():
            raise LearningError("Укажите почту длиной до 120 символов или оставьте поле пустым.")
        if email.strip() and not re.fullmatch(r"[^@\s]+@[^@\s]+", email.strip()):
            raise LearningError("Проверьте адрес электронной почты.")
        return {"name": name.strip(), "email": email.strip()}

    def learner_profile(self) -> dict[str, str] | None:
        with self.lock:
            path = self.state_dir / "profile.json"
            if is_link_or_junction(path):
                raise LearningError("Профиль должен храниться в учебной папке.")
            if not path.exists():
                return None
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return self._profile(data) if isinstance(data, dict) else None
            except (ValueError, LearningError):
                return None  # The learner can replace an invalid profile at first sign-in.

    def save_learner_profile(self, data: dict[str, Any]) -> dict[str, str]:
        profile = self._profile(data)
        with self.lock:
            write_atomic(self.state_dir / "profile.json", json.dumps(profile, ensure_ascii=False))
        return profile

    def reset_progress(self) -> dict:
        from smartrain.services.learn.jobs import WorkspaceJobLease

        with WorkspaceJobLease(self, "reset"), self.lock:
            old = self.load_progress()
            fresh = default_progress(old["track"])
            for name in ("projects", "attempts", "active_attempts", "activity_enabled", "last_device"):
                fresh[name] = old.get(name, fresh[name])
            fresh["reset_at"] = time.time()
            backup = self.state_dir / ("progress-before-reset-" + uuid.uuid4().hex + ".json")
            save_progress(backup, old, backup=False)
            self.save_progress(fresh)
            return {"backup": str(backup), "reset_at": fresh["reset_at"]}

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

    def project_dir(self, ident: str, track: str | None = None,
                    attempt_id: str | None = None) -> Path:
        data = self.load_progress()
        track = track or data["track"]
        key = f"{track}:{ident}"
        active_id = attempt_id or (data.get("active_attempts") or {}).get(key)
        for attempt in (data.get("attempts") or {}).get(key, []):
            if attempt.get("id") == active_id:
                candidate = Path(attempt.get("path", ""))
                folder = candidate if candidate.is_absolute() else self.root / candidate
                resolved = folder.resolve(strict=False)
                if self.root == resolved or self.root in resolved.parents:
                    return resolved
                raise LearningError("Папка активной попытки находится вне рабочего пространства")
        if attempt_id is not None:
            raise LearningError("Попытка не зарегистрирована для этого урока")
        return self.root / "work" / track / ident

    def project_manifest(self, ident: str) -> dict[str, Any]:
        unit = self.get_unit(ident)
        manifest = unit.get("project")
        if not isinstance(manifest, dict):
            raise LearningError(f"У урока {ident} нет манифеста проекта")
        return manifest

    def _project_file(self, folder: Path, rel: str, *, must_exist: bool = False) -> Path:
        relative = _safe_relative(rel)
        path = folder / relative
        resolved_root = folder.resolve()
        resolved = path.resolve(strict=False)
        if resolved != resolved_root and resolved_root not in resolved.parents:
            raise LearningError("Путь выходит за пределы проекта")
        if has_link_component(self.root, path):
            raise LearningError("Символические ссылки и junction в файлах урока запрещены")
        if must_exist and not path.is_file():
            raise LearningError(f"Файл проекта не найден: {rel}")
        return path

    def project_files(self, ident: str, track: str | None = None) -> list[dict[str, Any]]:
        folder = self.create_project(ident, track)
        manifest = self.project_manifest(ident)
        files: list[dict[str, Any]] = []
        for rel in manifest.get("editable_files", []):
            path = self._project_file(folder, rel)
            files.append({"path": rel, "exists": path.is_file(), "editable": True,
                          "size": path.stat().st_size if path.is_file() else 0})
        for rel in manifest.get("artifact_patterns", []):
            try:
                matches = folder.glob(str(rel))
                for path in matches:
                    if path.is_file() and not is_link_or_junction(path):
                        relative = path.relative_to(folder).as_posix()
                        try:
                            self._project_file(folder, relative, must_exist=True)
                        except LearningError:
                            continue
                        if relative not in {item["path"] for item in files}:
                            files.append({"path": relative, "exists": True, "editable": False,
                                          "size": path.stat().st_size})
            except (OSError, ValueError):
                continue
        return files

    def run_argv(self, ident: str, track: str | None = None) -> list[str]:
        folder = self.create_project(ident, track)
        if self.checks[self.get_unit(ident)["task"]]["kind"] == "applied":
            return [sys.executable, "-m", "smartrain.services.learn.applied_worker",
                    str(self.root), track or self.load_progress()["track"], ident]
        spec = self.project_manifest(ident).get("run") or {}
        kind = spec.get("kind")
        if kind == "python":
            script = self._project_file(folder, str(spec.get("target") or ""), must_exist=True)
            return [sys.executable, str(script)]
        if kind == "cli":
            return [sys.executable, "-m", "smartrain", *(str(arg) for arg in spec.get("args") or [])]
        raise LearningError("Для этого урока запуск не предусмотрен")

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
            lesson = _HINT_RE.sub("", course_resource(unit["source"])).strip()
            (folder / "lesson.md").write_text(lesson, encoding="utf-8")
        with self.lock:
            data = self.load_progress()
            key = f"{track}:{ident}"
            # Opening an already selected file (including a draft on return from
            # a replay) is a read. Do not rotate backups or change updated_at.
            if (data["track"] == track and data["tracks"][track]["current_unit"] == ident
                    and ident in data["tracks"][track]["viewed"]
                    and data.get("projects", {}).get(key, {}).get("path") == str(folder)
                    and credits.active(data, key)):
                return folder
            data["track"] = track
            state = data["tracks"][track]
            state["current_unit"] = ident
            if ident not in state["viewed"]:
                state["viewed"].append(ident)
            data.setdefault("projects", {})[key] = {"path": str(folder)}
            attempts = data.setdefault("attempts", {}).setdefault(key, [])
            if not attempts:
                attempt_id = f"{key}:attempt-1"
                attempts.append({"id": attempt_id, "path": str(folder), "created_at": time.time(),
                                 "unit_version": unit.get("version", 1)})
                data.setdefault("active_attempts", {})[key] = attempt_id
            else:
                active = data.setdefault("active_attempts", {}).get(key)
                if not any(item.get("id") == active for item in attempts):
                    data["active_attempts"][key] = attempts[-1]["id"]
            self.save_progress(data)
        return folder

    def new_attempt(self, ident: str, track: str | None = None, rel: str | None = None,
                    content: str | None = None) -> dict[str, Any]:
        # Allocate the number and directory in the same transaction as registration.
        with self.lock:
            return self._new_attempt_locked(ident, track, rel, content)

    def _new_attempt_locked(self, ident: str, track: str | None, rel: str | None,
                            content: str | None, imported=None, *, experiment=None) -> dict[str, Any]:
        unit = self.get_unit(ident)
        if content is not None and rel not in self.project_manifest(ident).get("editable_files", []):
            raise LearningError("Нельзя ответвить черновик в этот файл")
        data = self.load_progress()
        track = track or data["track"]
        if track not in unit["tracks"]:
            raise LearningError(f"unit {ident} not in track {track}")
        previous = self.create_project(ident, track)
        key = f"{track}:{ident}"
        attempts = (self.load_progress().get("attempts") or {}).get(key, [])
        number = len(attempts) + 1
        new_id = f"{key}:attempt-{number}"
        # New attempts use a short folder (attempts/02): SmarTrain runs inside it go deep (result_layout).
        # Attempts created earlier keep their recorded attempts/attempt-NN paths.
        folder = self.root / "work" / track / ident / "attempts" / f"{number:02d}"
        while folder.exists():
            number += 1
            new_id = f"{key}:attempt-{number}"
            folder = folder.parent / f"{number:02d}"
        _copy_starter(unit["starter"], folder)
        learner_lesson = _HINT_RE.sub("", course_resource(unit["source"])).strip()
        (folder / "lesson.md").write_text(learner_lesson, encoding="utf-8")
        branch = content is not None
        if branch:
            # A conflict branch carries only editable source files, never training outputs.
            for editable in self.project_manifest(ident).get("editable_files", []):
                source_file = self._project_file(previous, editable)
                target_file = self._project_file(folder, editable)
                if source_file.is_file() and source_file != target_file:
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_file, target_file)
            branch_file = self._project_file(folder, str(rel))
            branch_file.parent.mkdir(parents=True, exist_ok=True)
            branch_file.write_bytes(str(content).encode("utf-8"))
        with self.lock:
            data = self.load_progress()
            data.setdefault("attempts", {}).setdefault(key, []).append(
                {"id": new_id, "path": str(folder), "created_at": time.time(), "unit_version": unit.get("version", 1),
                 "branched_from": attempts[-1].get("id") if branch and attempts else None}
            )
            if imported:
                data.setdefault("requirements", {})[new_id] = imported
            if experiment:
                # This ungraded run must not change the active assignment, even
                # if the worker fails or is cancelled.
                data["attempts"][key][-1].update(experiment)
                self.save_progress(data)
                return {"attempt_id": new_id, "path": str(folder)}
            data.setdefault("active_attempts", {})[key] = new_id
            data.setdefault("projects", {})[key] = {"path": str(folder)}
            data["tracks"][track]["current_unit"] = ident
            self.save_progress(data)
        code = self.read_code(ident, track)
        return {"attempt_id": new_id, "path": str(folder), "branched": branch,
                "code": code, "unit": self.unit_view(ident, track)}

    def activate_attempt(self, ident: str, track: str, attempt_id: str) -> dict[str, Any]:
        unit = self.get_unit(ident)
        if track not in unit["tracks"]:
            raise LearningError(f"unit {ident} not in track {track}")
        key = f"{track}:{ident}"
        with self.lock:
            data = self.load_progress()
            attempt = next((item for item in (data.get("attempts") or {}).get(key, [])
                            if item.get("id") == attempt_id), None)
            if attempt is None:
                raise LearningError("Попытка не зарегистрирована для этого урока и маршрута")
            raw_path = Path(str(attempt.get("path") or ""))
            candidate = raw_path if raw_path.is_absolute() else self.root / raw_path
            candidate = Path(os.path.abspath(candidate))
            if has_link_component(self.root, candidate):
                raise LearningError("Папка попытки содержит символическую ссылку или находится вне обучения")
            try:
                folder = candidate.resolve(strict=True)
            except OSError as exc:
                raise LearningError("Папка попытки больше недоступна") from exc
            if self.root not in folder.parents or not folder.is_dir():
                raise LearningError("Папка попытки больше недоступна")
            data.setdefault("active_attempts", {})[key] = attempt_id
            data.setdefault("projects", {})[key] = {"path": str(folder)}
            data["track"] = track
            data["tracks"][track]["current_unit"] = ident
            self.save_progress(data)
        self._activity("attempt_activated", track=track, unit_id=ident, attempt_id=attempt_id)
        return {"unit_id": ident, "track": track, "attempt_id": attempt_id,
                "path": str(folder), "active": True}

    def set_track(self, track: str) -> dict[str, Any]:
        if track not in TRACKS:
            raise LearningError("track must be operator or engineer")
        with self.lock:
            data = self.load_progress()
            data["track"] = track
            self.save_progress(data)
            self._activity("route_changed", track=track)
            return self.load_progress()

    def _practice_inputs(self, folder, unit):
        if credits.required_items(unit) != credits.PHASES:
            return None
        # A transfer edits the exercise's target, while the other inputs must
        # still match the approved practice (e.g. data.yaml in lesson 5).
        manifest = unit["project"]
        target = manifest.get("default_by_phase", {}).get("transfer") or manifest["default_file"]
        if unit["id"] != "ult_01_dataset":
            # Training can create its own dataset, cache and weights on the
            # first ordinary run after a successful practice in a clean copy.
            # Only explicitly selected inputs belong to both phases here.
            patterns = [p for p in manifest.get("input_patterns", []) if p.startswith("inputs/")]
            unit = dict(unit, project=dict(manifest, input_patterns=patterns))
        return self._source_fingerprint(folder, unit, exclude=target)

    def _requirements(self, unit, data, key, track):
        if unit["project"]["interaction"] != "code":
            return {}
        attempt = credits.active(data, key)
        # An untouched attempt cannot have stale receipts. Avoid scanning all its photos
        # on each navigation before the first successful check.
        if not attempt or not data.get("requirements", {}).get(attempt["id"]):
            return credits.requirements(unit, data, key, self.checks, None)
        folder = self.project_dir(unit["id"], track, attempt["id"])
        return credits.requirements(unit, data, key, self.checks, self._source_fingerprint(folder, unit),
                                    self._practice_inputs(folder, unit))

    def _assessment(self, unit, data, track):
        """One projection of current credit for CLI, cards, skills and recommendations."""
        ident = unit["id"]
        key = f"{track}:{ident}"
        state = data["tracks"][track]
        history = ident in state["completed"] or ident in state["mastered"]
        req = self._requirements(unit, data, key, track)
        if req:
            earned = req["earned"]
            done = "practice" in earned or "project" in earned
            missing = req["missing"]
            previous = data.get("requirements", {}).get(data["active_attempts"].get(key), {})
            invalidated = any(item in previous for item in missing)
            recheck = bool(missing and (invalidated or (history and (req["upgrade"] or not done))))
            if missing == ["transfer"] and credits.required_items(unit) == credits.PHASES:
                last = data["verified_files"].get(key, {})
                if last.get("attempt_id") == data["active_attempts"].get(key) and last.get("phase") == "transfer":
                    recheck = True
                # The first edit for the new variant needs checking, but the
                # independent practice is already earned.
                recheck |= earned["practice"]["fingerprint"] != self._source_fingerprint(
                    self.project_dir(ident, track, data["active_attempts"][key]), unit)
            return dict(completed=done, mastered=not missing, needs_recheck=recheck, requirements=req)
        receipt = data["verified_files"].get(key, {})
        current = bool(receipt and receipt.get("task_id") == unit["task"]
                       and receipt.get("unit_version") == unit.get("version", 1)
                       and receipt.get("check_version", 1) == self.checks[unit["task"]].get("version", 1)
                       and receipt.get("attempt_id") == data["active_attempts"].get(key)
                       and receipt.get("input_fingerprint") == self._source_fingerprint(self.project_dir(ident, track), unit))
        return dict(completed=current and ident in state["completed"], mastered=current and ident in state["mastered"],
                    needs_recheck=key in data.get("superseded_quizzes", {}) or (history and not current), requirements={})

    def upgrade(self, ident, track, source_id, *, preview=True, expected=None):
        from .jobs import WorkspaceJobLease
        with WorkspaceJobLease(self, "upgrade"), self.lock:
            unit = self.get_unit(ident)
            data = self.load_progress()
            key = f"{track}:{ident}"
            attempt = credits.active(data, key)
            if (ident not in (*credits.LEGACY, credits.PROJECT) or not source_id
                    or source_id != attempt.get("id") or attempt.get("unit_version", 0) >= unit["version"]):
                raise LearningError("Попытка изменилась или уже обновлена", status=409)
            earned, missing, _ = credits.review(self, unit, track, source_id, data)
            fingerprint = self._source_fingerprint(self.project_dir(ident, track, source_id), unit)
            plan = _sha256(json.dumps([source_id, data.get("reset_at"), fingerprint, earned, missing],
                                      sort_keys=True).encode())
            if preview:
                return {"earned": earned, "missing": missing, "plan": plan}
            if expected != plan:
                raise LearningError("Результаты изменились. Откройте предварительный просмотр снова.", status=409)
            result = self._new_attempt_locked(ident, track, None, None, imported=earned)
            return result

    def public_progress(self) -> dict[str, Any]:
        """Project history into the same active-attempt view as the catalog."""
        data = self.load_progress()
        for track, state in data["tracks"].items():
            units = self.list_units(track, snapshot=data)
            state["historical_mastered"] = state["mastered"]
            state["historical_completed"] = state["completed"]
            state["previous_programme"] = data.get("programme_history", {}).get(track)
            current = [u for u in units if u["mastered"] and not u["needs_recheck"]]
            completed = [u for u in units if u["completed"] and
                         (not u["needs_recheck"] or "practice" in u.get("requirements", {}).get("earned", {}))]
            for key, group in (("completed", completed), ("mastered", current)):
                state[key] = [u["id"] for u in group]
            state["mastered_skills"] = sorted({skill for u in current for skill in u["skills"]})
            state["practiced_skills"] = sorted({skill for u in completed for skill in u["skills"]})
        data.update(data["tracks"][data["track"]])
        return data

    def list_units(self, track: str | None = None, *, snapshot=None) -> list[dict[str, Any]]:
        data = snapshot if snapshot is not None else self.load_progress()
        track = track or data["track"]
        if track not in TRACKS:
            raise LearningError("track must be operator or engineer")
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
                    "theory": self._theory_score(unit, f"{track}:{unit['id']}", data),
                    **self._assessment(unit, data, track),
                    "intro": unit.get("objective") or unit.get("operator_intro") or unit.get("engineer_intro") or "",
                    "skills": list(unit.get("skills") or []),
                }
            )
        return result

    def next_unit(self, track: str | None = None) -> dict[str, Any] | None:
        for unit in self.list_units(track):
            if unit["needs_recheck"] or not unit["mastered"]:
                return unit
        return None

    def unit_view(self, ident: str, track: str | None = None) -> dict[str, Any]:
        unit = self.get_unit(ident)
        data = self.load_progress()
        track = track or data["track"]
        if track not in unit["tracks"]:
            raise LearningError(f"unit {ident} not in track {track}")
        state = data["tracks"][track]
        source = course_resource(unit["source"])
        hints = unit.get("hints") or _split_hints(source)
        lesson_markdown = _HINT_RE.sub("", source).strip()
        used = int((state.get("hints_used") or {}).get(ident) or 0)
        manifest = self.project_manifest(ident)
        folder = self.project_dir(ident, track)
        key = f"{track}:{ident}"
        active_attempt_id = (data.get("active_attempts") or {}).get(key)
        assessment = self._assessment(unit, data, track)
        req = assessment["requirements"]
        in_transfer = bool(unit.get("transfer_task")) and "practice" in req.get("earned", {})
        if self.replay:
            if (ident, track) != (self.replay["id"], self.replay["track"]):
                raise LearningError("Учебная копия относится к другому заданию.", status=409)
            in_transfer = self.replay["phase"] == "transfer"
        if req:
            if req["upgrade"] and ident in credits.LEGACY:
                manifest = dict(manifest, default_file=manifest["run"]["target"], default_by_phase={})
            elif req["code_only"]:
                manifest = dict(manifest, default_file="solution.py", default_by_phase={})
        if unit.get("check_level") == "transfer":
            in_transfer = True
        task_id = unit.get("transfer_task") if in_transfer else unit.get("task")
        if unit.get("check_level") == "transfer":
            task_id = unit.get("task")
        quiz_questions = []
        quiz_stimuli = []
        quiz_history = {}
        quiz_question_start = 1
        quiz_question_total = 0
        check = self.checks.get(task_id or "", {})
        if manifest.get("interaction") == "quiz" and check.get("kind") == "quiz":
            practice_check = self.checks.get(unit.get("task") or "", {})
            transfer_check = self.checks.get(unit.get("transfer_task") or "", {})
            practice_questions = practice_check.get("questions") or []
            transfer_questions = transfer_check.get("questions") or []
            quiz_question_start = len(practice_questions) + 1 if in_transfer else 1
            quiz_question_total = len(practice_questions) + len(transfer_questions)
            history = (data.get("quiz_history") or {}).get(key) or {}
            for history_phase, entry in history.items():
                if not isinstance(entry, dict):
                    continue
                history_check = self.checks.get(str(entry.get("task_id") or ""), {})
                if (history_phase in {"practice", "transfer"}
                        and entry.get("attempt_id") == active_attempt_id
                        and entry.get("unit_version") == unit.get("version", 1)
                        and entry.get("check_version", 1) == history_check.get("version", 1)):
                    if entry.get("editorial_version", 1) != history_check.get("editorial_version", 1):
                        # Older wrong choices may now have different wording. Keep the achievement.
                        continue
                    quiz_history[history_phase] = entry
            quiz_questions = [
                {"id": q.get("id"), "prompt": q.get("prompt"),
                 "stimulus_id": q.get("stimulus_id"),
                 "options": [{"id": option.get("id"), "text": option.get("text")}
                             for option in q.get("options") or []]}
                for q in check.get("questions") or []
            ]
            quiz_stimuli = self._public_stimuli(check)
        return {
            "id": ident,
            "title": unit["title"],
            "category": unit["category"],
            "duration_minutes": unit.get("duration_minutes"),
            "track": track,
            "intro": unit.get("objective") or unit.get("operator_intro") or unit.get("engineer_intro") or "",
            "objective": unit.get("objective"),
            "markdown": lesson_markdown,
            "assignment": _assignment_prompt(source),
            "hints_total": len(hints),
            "hints_revealed": used,
            "hints": hints[:used],
            "task_id": task_id,
            "phase": "transfer" if in_transfer else "practice",
            "in_transfer": in_transfer,
            "transfer_prompt": unit.get("transfer_prompt"),
            "has_transfer": bool(unit.get("transfer_task")),
            **assessment,
            "project_runs": data.get("project_runs", {}).get(active_attempt_id, {}),
            "historical_mastered": ident in state["mastered"],
            "interaction": manifest.get("interaction", "code"),
            "project": manifest,
            "default_file": manifest.get("default_file", ""),
            "first_step": manifest.get("first_step", ""),
            "result_location": manifest.get("result_location", ""),
            "quiz_context": hashlib.sha256(
                f"{self.root}|{key}|{active_attempt_id}|{unit.get('version', 1)}|{task_id}|{data.get('reset_at', 0)}".encode()
            ).hexdigest(),
            "quiz_editorial_version": check.get("editorial_version", 1),
            "quiz_questions": quiz_questions,
            "quiz_stimuli": quiz_stimuli,
            "quiz_question_start": quiz_question_start,
            "quiz_question_total": quiz_question_total,
            "quiz_history": quiz_history,
            "project_dir": str(folder),
            "attempts": [
                {"id": item.get("id"), "created_at": item.get("created_at"),
                 "active": item.get("id") == active_attempt_id}
                for item in (data.get("attempts") or {}).get(key, [])
            ],
            "glossary": self._lesson_glossary(lesson_markdown),
            "self_check": None if self.replay else self._self_check_view(unit, key, data),
            "available_demos": self.available_demos(unit),
            "models": self.model_status(unit),
            "skills": [
                {"id": skill, "name": self._catalog_data.get("skill_names", {}).get(skill, skill)}
                for skill in unit.get("skills") or []
            ],
        }

    def model_status(self, unit: dict[str, Any]) -> list[dict[str, Any]]:
        """Report whether each pretrained model a lesson needs is already on this computer."""
        from smartrain.core.training.managed_model_resolver import (
            PINNED_MODELS,
            managed_runtime_model,
            verified_cached_model,
        )

        status = []
        for name in unit.get("requires_models") or []:
            spec = PINNED_MODELS.get(str(name).casefold())
            if spec is None:
                continue
            runtime = managed_runtime_model(name)
            cached = None if runtime is not None else verified_cached_model(name, self.root)
            status.append({
                "name": name,
                "ready": runtime is not None or cached is not None,
                "source": "managed-runtime" if runtime is not None else ("learn-cache" if cached else None),
                "size_bytes": int(spec["size"]),
                "license": spec.get("license"),
            })
        return status

    def prepare_model(self, name: str, *, cancel_event=None, progress_callback=None) -> dict[str, Any]:
        """Download one pinned model into the shared Learn cache (verified by size and SHA-256)."""
        from smartrain.core.training.managed_model_resolver import PINNED_MODELS, prefetch_learn_model

        key = str(name or "").strip().casefold()
        if key not in PINNED_MODELS:
            raise LearningError("Эта модель не входит в курс")
        if not any(key == str(item).casefold() for unit in self.units.values()
                   for item in unit.get("requires_models") or []):
            raise LearningError("Эта модель не нужна ни одному уроку")
        with StateLock(self.state_dir / f"model-{key}.lock"):
            try:
                if cancel_event is None and progress_callback is None:
                    prefetch_learn_model(key, self.root)
                else:
                    prefetch_learn_model(key, self.root, cancel_event=cancel_event, progress_callback=progress_callback)
            except ValueError as exc:
                raise LearningError(str(exc)) from exc
            except OSError as exc:
                raise LearningError(
                    "Не удалось скачать модель: нет подключения к интернету или сервер недоступен. "
                    f"Повторите позже или выполните `smartrain learn doctor --prefetch`. ({exc})"
                ) from exc
        return {"name": key, "ready": True, "source": "learn-cache"}

    def available_demos(self, unit: dict[str, Any]) -> list[dict[str, Any]]:
        """Return learner-safe status for the fixed, catalogued demonstrations."""
        demos = []
        for demo_id in unit.get("demos") or []:
            if demo_id != "yolo_info" or unit.get("id") != "yolo_01_overview":
                continue
            from smartrain.core.training.managed_model_resolver import (
                managed_runtime_model,
                verified_cached_model,
            )

            model_path = managed_runtime_model("yolo11n.pt") or verified_cached_model("yolo11n.pt", self.root)
            demos.append({
                "id": demo_id,
                "title": "Посмотреть сведения о готовой модели",
                "ready": model_path is not None,
                "model": "yolo11n.pt",
                "message": ("Закреплённая модель готова к локальной демонстрации." if model_path else
                            "Модель ещё не подготовлена. Выполните `smartrain learn doctor --prefetch`, "
                            "затем повторите демонстрацию."),
            })
        return demos

    @staticmethod
    def _public_questions(check: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"id": q.get("id"), "prompt": q.get("prompt"),
             "stimulus_id": q.get("stimulus_id"),
             "options": [{"id": option.get("id"), "text": option.get("text")} for option in q.get("options") or []]}
            for q in check.get("questions") or []
        ]

    @staticmethod
    def _public_stimuli(check: dict[str, Any]) -> list[dict[str, Any]]:
        """Return only learner-facing visual material, never quiz keys or rationale."""
        public = []
        for item in check.get("stimuli") or []:
            table = item.get("table") or {}
            public.append({
                "id": item.get("id"), "image": item.get("image"),
                "alt": item.get("alt"),
                "table": {
                    "caption": table.get("caption"),
                    "columns": list(table.get("columns") or []),
                    "rows": [list(row) for row in table.get("rows") or []],
                },
            })
        return public

    def _lesson_glossary(self, markdown: str) -> dict[str, dict[str, str]]:
        glossary = load_glossary()
        return {ref: glossary[ref] for ref in dict.fromkeys(glossary_refs(markdown)) if ref in glossary}

    @staticmethod
    def require_answers(check: dict[str, Any], answers: dict[str, Any] | None) -> None:
        if check.get("kind") != "quiz":
            return
        if not isinstance(answers, dict) or any(
            answers.get(q["id"]) not in [o["id"] for o in q["options"]] for q in check["questions"]
        ):
            raise LearningError("Ответьте на все вопросы.", code="quiz_incomplete")

    def review_self_check(self, ident: str, track: str, question_id: str, submission_id: str) -> dict:
        unit = self.get_unit(ident)
        with self.lock:
            view = self._self_check_view(unit, f"{track}:{ident}", self.load_progress())
            last = (view or {}).get("last") or {}
            if not submission_id or submission_id != last.get("submission_id"):
                raise LearningError("Обновите самопроверку.", status=409, code="review_stale")
            answer = next((a for a in last["diagnostics"] if a["question_id"] == question_id), None)
            if not answer or answer["correct"] is not False:
                raise LearningError("Разбор доступен для ошибочного ответа самопроверки.")
            check = self.checks[unit["self_check"]]
            question = next(q for q in check["questions"] if q["id"] == question_id)
            options = {o["id"]: o for o in question["options"]}
            return {"answer": options[question["correct"]]["text"], "explanation": question["explanation"],
                    "reason": options[answer["selected"]]["why"]}

    def _last_self_check(self, unit: dict, key: str, data: dict) -> dict | None:
        check = self.checks.get(str(unit.get("self_check") or ""))
        if not check or check.get("kind") != "quiz":
            return None
        last = (data.get("self_checks") or {}).get(key) or {}
        if (last.get("unit_version") != unit.get("version", 1)
                or last.get("editorial_version", 1) != check.get("editorial_version", 1)
                or last.get("check_version", 1) != check.get("version", 1)
                or last.get("attempt_id") != data.get("active_attempts", {}).get(key)):
            return None
        return last

    def _theory_score(self, unit: dict, key: str, data: dict) -> dict | None:
        if not unit.get("self_check"):
            return None
        last = self._last_self_check(unit, key, data)
        if not last:
            return {"submitted": False}
        return {"submitted": True, **{k: last.get(k) for k in ("correct", "total", "checked_at")}}

    def _self_check_view(self, unit: dict[str, Any], key: str, data: dict) -> dict[str, Any] | None:
        check = self.checks.get(str(unit.get("self_check") or ""))
        if not check or check.get("kind") != "quiz":
            return None
        last = self._last_self_check(unit, key, data)
        return {"editorial_version": check.get("editorial_version", 1),
                "questions": self._public_questions(check),
                "stimuli": self._public_stimuli(check), "last": last or None}

    def self_check(self, ident: str, track: str | None, answers: dict[str, Any] | None) -> dict[str, Any]:
        """Grade the lesson's self-check quiz. It never changes completion or mastery."""
        unit = self.get_unit(ident)
        check = self.checks.get(str(unit.get("self_check") or ""))
        if not check or check.get("kind") != "quiz":
            raise LearningError(f"у урока {ident} нет вопросов для самопроверки")
        self.require_answers(check, answers)
        ok, diagnostics = _evaluate_quiz(check, answers)
        correct = sum(bool(item["correct"]) for item in diagnostics)
        with self.lock:
            data = self.load_progress()
            track = track or data["track"]
            if track not in TRACKS:
                raise LearningError("track must be operator or engineer")
            entry = {
                "submission_id": uuid.uuid4().hex,
                "editorial_version": check.get("editorial_version", 1),
                "check_version": check.get("version", 1),
                "attempt_id": data.get("active_attempts", {}).get(f"{track}:{ident}"),
                "unit_version": unit.get("version", 1), "ok": ok, "correct": correct,
                "total": len(diagnostics), "diagnostics": diagnostics,
                "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            data.setdefault("self_checks", {})[f"{track}:{ident}"] = entry
            self.save_progress(data)
        return {"unit_id": ident, "track": track, **entry}

    def reveal_hint(self, ident: str | None = None, track: str | None = None) -> dict[str, Any]:
        data = self.load_progress()
        track = track or data["track"]
        if track not in TRACKS:
            raise LearningError("track must be operator or engineer")
        state = data["tracks"][track]
        ident = ident or state.get("current_unit")
        if not ident:
            raise LearningError("no current unit")
        self.unit_view(ident, track)
        source = course_resource(self.get_unit(ident)["source"])
        hints = self.get_unit(ident).get("hints") or _split_hints(source)
        with self.lock:
            data = self.load_progress()
            used = int((data["tracks"][track].get("hints_used") or {}).get(ident) or 0)
            if used >= len(hints):
                return {"hint": None, "hints_revealed": used, "hints_total": len(hints), "done": True}
            used += 1
            data["tracks"][track].setdefault("hints_used", {})[ident] = used
            self.save_progress(data)
            self._activity("hint_used", track=track, unit_id=ident, hint_index=used)
            return {"hint": hints[used - 1], "hints": hints[:used], "hints_revealed": used,
                    "hints_total": len(hints), "done": used >= len(hints)}

    def read_code(self, ident: str, track: str | None = None, rel: str | None = None) -> dict[str, Any]:
        self.get_unit(ident)
        folder = self.create_project(ident, track)
        manifest = self.project_manifest(ident)
        if manifest.get("interaction") != "code":
            return {"path": "", "relative_path": "", "content": "", "sha256": "",
                    "editable": False, "files": []}
        view = self.unit_view(ident, track)
        manifest = view["project"]
        selected = rel or str((manifest.get("default_by_phase") or {}).get(
            view["phase"], manifest.get("default_file") or ""))
        if selected not in manifest.get("editable_files", []):
            raise LearningError(f"Файл {selected!r} не разрешён для редактирования в уроке {ident}")
        path = self._project_file(folder, selected)
        if not path.is_file():
            raise LearningError(f"Файл редактора не найден: {selected}")
        payload = path.read_bytes()
        try:
            content = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LearningError(f"Файл {selected} не является текстом UTF-8") from exc
        return {"path": str(path), "relative_path": selected, "content": content,
                "sha256": _sha256(payload), "editable": True,
                "edit_targets": edit_targets(content,
                    fields=(manifest.get("edit_fields") or {}).get(selected, []),
                    label_class=1 if ident == "ult_01_dataset" and selected.endswith("test_8.txt") else None),
                "files": self.project_files(ident, track)}

    def save_code(self, ident: str, content: str, sha256: str, track: str | None = None,
                  rel: str | None = None) -> dict[str, Any]:
        info = self.read_code(ident, track, rel)
        if not info.get("editable"):
            raise LearningError("В этом уроке нет редактируемых файлов")
        path = Path(info["path"])
        expected = str(sha256 or "")
        current_bytes = path.read_bytes()
        current_hash = _sha256(current_bytes)
        if current_hash != expected:
            try:
                disk_content = current_bytes.decode("utf-8")
            except UnicodeDecodeError:
                disk_content = ""
            raise LearningConflict(str(info["relative_path"]), expected, current_hash, disk_content)
        encoded = content.encode("utf-8")
        temp_name: str | None = None
        with self.lock:
            # Recheck while holding the workspace lock before atomically replacing.
            current_bytes = path.read_bytes()
            current_hash = _sha256(current_bytes)
            if current_hash != expected:
                raise LearningConflict(str(info["relative_path"]), expected, current_hash,
                                       current_bytes.decode("utf-8", errors="replace"))
            try:
                with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.",
                                                 suffix=".tmp", delete=False) as handle:
                    temp_name = handle.name
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, path)
                temp_name = None
            finally:
                if temp_name:
                    try:
                        Path(temp_name).unlink()
                    except OSError:
                        pass
        new_hash = _sha256(encoded)
        return {"path": str(path), "relative_path": info["relative_path"], "sha256": new_hash,
                "editable": True}

    def starter_update(self, ident: str, track: str) -> dict | None:
        if ident not in _LEGACY_STARTERS:
            return None
        name, *known = _LEGACY_STARTERS[ident]
        folder = self.project_dir(ident, track)
        path = self._project_file(folder, name)
        if not path.is_file():
            return None
        raw = path.read_bytes()
        normalized = raw.replace(b"\r\n", b"\n")
        if b"configure_learn_execution(training=True)" in normalized:
            return None
        return {"file": name, "sha256": _sha256(raw), "unchanged": _sha256(normalized) in known}

    def update_starter(self, ident: str, track: str, expected: str) -> dict:
        from smartrain.services.learn.jobs import WorkspaceJobLease

        with WorkspaceJobLease(self, "update-starter"), self.lock:
            update = self.starter_update(ident, track)
            if not update or not update["unchanged"] or expected != update["sha256"]:
                raise LearningError("Скрипт изменился. Для обновления создайте новую попытку.", status=409)
            name = update["file"]
            folder = self.project_dir(ident, track)
            original = self._project_file(folder, name).read_bytes()
            if _sha256(original) != expected:
                raise LearningError("Файл изменился на диске", status=409)
            backup = name + ".0.0.9-" + uuid.uuid4().hex[:8] + ".bak"
            with self._project_file(folder, backup).open("xb") as stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
            starter = self.get_unit(ident)["starter"]
            self.save_code(ident, course_resource(f"{starter}/{name}"), expected, track, name)
            return {"backup": backup, "updated": name}

    def open_project_folder(self, ident: str, track: str | None = None,
                            attempt_id: str | None = None) -> dict[str, Any]:
        unit = self.get_unit(ident)
        with self.lock:
            data = self.load_progress()
            track = track or data["track"]
            key = f"{track}:{ident}"
            active = data["active_attempts"].get(key)
            if track not in unit["tracks"] or not active or (attempt_id is not None and active != attempt_id):
                raise LearningError("Текущая попытка изменилась. Обновите урок.", status=409)
            record = next((a for a in data["attempts"][key] if a["id"] == active), None)
            if not record or has_link_component(self.root, self.root / record["path"]):
                raise LearningError("Папка попытки недоступна.")
            folder = self.project_dir(ident, track, active)
            if self.replay is not None:
                if active != self.replay["replay_id"] or folder != (self.root / "p").resolve():
                    raise LearningError("Папка не относится к уроку.")
            else:
                base = self.root / "work" / track / ident
                if folder != base and (base / "attempts") not in folder.parents:
                    raise LearningError("Папка не относится к уроку.")
        return self.open_folder(folder)

    def open_folder(self, folder: Path, selected: Path | None = None) -> dict[str, Any]:
        from smartrain.services.learn.file_manager import show

        if has_link_component(self.root, selected or folder) or self.root not in folder.resolve().parents:
            raise LearningError("Папка недоступна.")
        try:
            return show(folder, selected)
        except OSError as exc:
            raise LearningError(f"Не удалось открыть папку {folder}. {exc}") from exc

    def open_external_file(self, ident: str, track: str | None = None, rel: str | None = None,
                           attempt_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if attempt_id is not None:
                progress = self.load_progress()
                key = f"{track or progress['track']}:{ident}"
                if progress["active_attempts"].get(key) != attempt_id:
                    raise LearningError("Текущая попытка изменилась. Обновите урок.", status=409)
            info = self.read_code(ident, track, rel)
        if not info.get("editable"):
            raise LearningError("Для этого урока нет файла внешнего редактора")
        editor = "auto"
        argv: list[str] | None = None
        settings = self.state_dir / "learning.toml"
        if settings.is_file():
            try:
                if sys.version_info >= (3, 11):
                    import tomllib
                else:
                    import tomli as tomllib
                config = tomllib.loads(settings.read_text(encoding="utf-8"))
                editor = config.get("editor", "auto")
                custom = config.get("editor_argv")
                if isinstance(custom, list) and all(isinstance(item, str) for item in custom):
                    argv = [item.replace("{file}", info["path"]) for item in custom]
            except (OSError, ValueError):
                raise LearningError(f"Не удалось прочитать настройки редактора: {settings}")
        candidates: list[tuple[list[str], str]] = []
        if argv:
            candidates.append((argv, Path(argv[0]).name or "настроенный редактор"))
        elif editor == "idle":
            if self._idle_available():
                candidates.append(([sys.executable, "-m", "idlelib", info["path"]], "IDLE"))
        else:
            if editor == "auto":
                candidates.extend(self._vscode_commands(info["path"]))
            if Path(info["path"]).suffix.lower() == ".py" and self._idle_available():
                candidates.append(([sys.executable, "-m", "idlelib", info["path"]], "IDLE"))
        if os.name != "nt" and sys.platform != "darwin" and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            raise LearningError(f"Нет графического сеанса для внешнего редактора. Файл доступен в браузере: {info['path']}")
        failures: list[str] = []
        for command, name in candidates:
            try:
                process = subprocess.Popen(command, cwd=str(Path(info["path"]).parent),
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(0.15)
                if process.poll() not in (None, 0):
                    failures.append(f"{name} завершился с кодом {process.returncode}")
                    continue
                return {"path": info["path"], "opened": True, "editor": name,
                        "command": command[0]}
            except OSError as exc:
                failures.append(str(exc))
                continue
        detail = f" Причина: {'; '.join(failures)}." if failures else ""
        raise LearningError(
            f"Не удалось запустить внешний редактор.{detail} Настройте {settings} "
            f"(editor = \"auto\" | \"idle\" или editor_argv = [\"редактор\", \"{{file}}\"]). "
            f"Файл можно открыть из браузера: {info['path']}"
        )

    @staticmethod
    def _idle_available() -> bool:
        return importlib.util.find_spec("idlelib") is not None and importlib.util.find_spec("tkinter") is not None

    @staticmethod
    def _vscode_commands(file_path: str) -> list[tuple[list[str], str]]:
        candidates: list[Path] = []
        command = shutil.which("code.exe" if os.name == "nt" else "code")
        if command:
            resolved = Path(command)
            if resolved.suffix.lower() == ".exe":
                candidates.append(resolved)
            elif os.name == "nt":
                # The PATH entry is usually Code.cmd under <VS Code>/bin. Start
                # Code.exe directly: launching a batch shim with Popen often
                # flashes a console or returns before the editor actually opens.
                candidates.extend((resolved.parent.parent / "Code.exe", resolved.parent / "Code.exe"))
        if os.name == "nt":
            roots = [
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code",
                Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "Microsoft VS Code",
                Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")) / "Microsoft VS Code",
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code Insiders",
            ]
            candidates.extend(root / "Code.exe" for root in roots)
        result: list[tuple[list[str], str]] = []
        seen: set[str] = set()
        for executable in candidates:
            key = str(executable).casefold()
            if key in seen or not executable.is_file():
                continue
            seen.add(key)
            result.append(([str(executable), "--reuse-window", file_path], executable.parent.name))
        if os.name != "nt" and command:
            result.append(([command, "--reuse-window", file_path], "Visual Studio Code"))
        return result

    def _exercise_artifacts(self, result_root: Path, unit_id: str) -> list[dict[str, Any]]:
        root = result_root.resolve()
        patterns = self.project_manifest(unit_id).get("artifact_patterns") or []
        artifacts: dict[str, dict[str, Any]] = {}
        for raw_pattern in patterns:
            pattern = str(raw_pattern).replace("\\", "/")
            parts = pattern.split("/")
            if not pattern or pattern.startswith("/") or ":" in parts[0] or any(part == ".." for part in parts):
                continue
            try:
                matches = manifest_glob(root, pattern)
            except (OSError, ValueError):
                continue
            for match in matches:
                if is_link_or_junction(match) or has_link_component(root, match):
                    continue
                candidates = [match] if match.is_file() else match.rglob("*") if match.is_dir() else []
                for path in candidates:
                    if len(artifacts) >= 2000:
                        break
                    if is_link_or_junction(path) or has_link_component(root, path) or not path.is_file():
                        continue
                    try:
                        relative = path.resolve().relative_to(root).as_posix()
                        digest = hashlib.sha256()
                        with path.open("rb") as stream:
                            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                digest.update(chunk)
                        artifacts[relative] = {
                            "path": relative, "size": path.stat().st_size, "sha256": digest.hexdigest(),
                        }
                    except (OSError, ValueError):
                        continue
        return [artifacts[key] for key in sorted(artifacts)]

    def _write_exercise_report(
        self,
        *,
        result: dict[str, Any],
        result_dir: Path,
        result_root: Path,
        unit: dict[str, Any],
        ident: str,
        track: str,
        attempt_id: str,
        phase: str,
        task_id: str,
        source_fingerprint: str,
        expected_input_fingerprint: str | None,
    ) -> Path:
        from smartrain.services.learn.job_metrics import collect_metric_summaries

        base = result_dir.resolve()
        root = result_root.resolve()
        if root != base and base not in root.parents:
            root = base
        root.mkdir(parents=True, exist_ok=True)
        report_path = root / "learn-result.json"
        report = {
            "schema_version": 1,
            "job_id": result["job_id"],
            "unit_id": ident,
            "track": track,
            "attempt_id": attempt_id,
            "phase": phase,
            "task_id": task_id,
            "exercise_version": unit.get("version", 1),
            "check_version": result.get("check_version", self.checks.get(task_id, {}).get("version", 1)),
            "parameters": {
                "device": result.get("device"),
                "execution_profile": result.get("execution_profile"),
            },
            "inputs": {
                "source_fingerprint": source_fingerprint,
                "expected_input_fingerprint": expected_input_fingerprint,
                "data_fingerprint": self._data_fingerprint(self.project_dir(ident, track, attempt_id), unit),
                "editable_files": list(unit.get("project", {}).get("editable_files") or []),
                "input_patterns": list(unit.get("project", {}).get("input_patterns") or []),
            },
            "artifacts": self._exercise_artifacts(root, ident),
            "metrics": collect_metric_summaries(root, self.results_dir),
            "observations": {
                "status": result.get("status"),
                "ok": bool(result.get("ok")),
                "skipped": bool(result.get("skipped")),
                "stale": bool(result.get("stale")),
                "exit_code": result.get("exit_code"),
                "message": result.get("message") or result.get("detail"),
                "diagnostics": result.get("diagnostics") or [],
                "diagnostics_total": len(result.get("diagnostics") or []),
                "diagnostics_truncated": bool(result.get("diagnostics_truncated")),
                "not_checked": result.get("not_checked") or [],
            },
        }
        if unit.get("transfer_task") and result.get("ok") and not result.get("stale") and not result.get("skipped"):
            from .replay_inputs import snapshot_manifest
            report["inputs"]["replay_files"] = snapshot_manifest(root, unit)
        if result.get("project_sources"):
            report["inputs"]["project_sources"] = result["project_sources"]
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        public_root = Path(result.get("result_path") or result_dir).resolve()
        result["exercise_report"] = report_path.relative_to(public_root).as_posix()
        return report_path

    def run_check(
        self,
        task_id: str | None = None,
        *,
        device: str | None = None,
        track: str | None = None,
        unit_id: str | None = None,
        attempt_id: str | None = None,
        phase: str | None = None,
        expected_input_fingerprint: str | None = None,
        answers: dict[str, Any] | None = None,
        job_id: str | None = None,
        cancel_event: threading.Event | None = None,
        output_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        data = self.load_progress()
        track = track or data["track"]
        if track not in TRACKS:
            raise LearningError("track must be operator or engineer")
        state = data["tracks"][track]
        ident = unit_id or state.get("current_unit")
        if not ident:
            raise LearningError("no current unit; run start first")
        unit = self.get_unit(ident)
        view = self.unit_view(ident, track)
        phase = phase or str(view["phase"])
        if phase not in {"practice", "transfer"}:
            raise LearningError("Неизвестный этап проверки")
        if view.get("requirements") and phase != view["phase"]:
            raise LearningError("Проверка не соответствует текущему этапу урока", status=409)
        expected_task = unit.get("task") if phase == "practice" else (
            unit.get("transfer_task") or unit.get("task")
        )
        if unit.get("check_level") == "transfer":
            expected_task = unit.get("task")
        task_id = task_id or expected_task
        if not task_id:
            raise LearningError("unit has no task")
        self.require_answers(self.checks.get(task_id, {}), answers)
        if task_id != expected_task:
            raise LearningError("Проверка не соответствует этапу урока")
        if attempt_id is None:
            folder = self.create_project(ident, track)
            progress_at_start = self.load_progress()
            attempt_id = (progress_at_start.get("active_attempts") or {}).get(f"{track}:{ident}")
            if not attempt_id:
                raise LearningError("Не зарегистрирована активная попытка урока")
        else:
            folder = self.project_dir(ident, track, attempt_id)
            if not folder.is_dir():
                raise LearningError("Папка попытки больше недоступна")
        before = self._source_fingerprint(folder, unit)
        job_id = job_id or uuid.uuid4().hex
        # Short folder names keep SmarTrain's deep run files under the Windows path limit (result_layout).
        result_dir = new_result_dir(self.results_dir, job_id)
        req = view.get("requirements") or {}
        code_only = req.get("code_only", False)
        if req.get("upgrade"):
            raise LearningError("Откройте обновлённое задание в новой попытке.", status=409)
        if self.checks[task_id]["kind"] == "applied":
            from .applied import grade as grade_applied
            result = grade_applied(self, folder, ident, track, attempt_id, result_dir / RESULT_PROJECT_DIRNAME)
            result.update(task_id=task_id, check_version=self.checks[task_id]["version"])
        elif ident == credits.PROJECT:
            from .capstone import grade as grade_capstone
            try:
                result = grade_capstone(self, folder, attempt_id, result_dir, self.checks[task_id], cancel_event, output_callback)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                result = dict(ok=False, status=1, exit_code=1, kind="project", detail=str(exc))
            result.update(task_id=task_id, check_version=self.checks[task_id]["version"])
        elif code_only:
            result = credits.check_code_only(self, unit, folder, track, req, cancel_event)
            result.update(task_id=task_id, kind="code", check_version=self.checks[task_id]["version"])
        else:
            result = check_task(task_id, folder, device=device, answers=answers,
                                workdir=result_dir, record_workdir=True,
                                learn_root=self.root, project_dirname=RESULT_PROJECT_DIRNAME,
                                clean_paths=unit.get("project", {}).get("check_clean_paths", []),
                                include_patterns=[*unit["project"].get("editable_files", []),
                                                  *unit["project"].get("support_files", []),
                                                  *unit["project"].get("input_patterns", [])],
                                cancel_event=cancel_event, output_callback=output_callback)
        after = self._source_fingerprint(folder, unit)
        stale = before != after or (
            expected_input_fingerprint is not None and before != expected_input_fingerprint
        ) or bool(req and self.load_progress()["active_attempts"].get(f"{track}:{ident}") != attempt_id)
        result.update({"job_id": job_id, "unit_id": ident, "track": track, "phase": phase,
                       "attempt_id": attempt_id,
                       "unit_version": unit.get("version", 1),
                       "stale": stale, "input_fingerprint": before,
                       "result_path": result.get("workdir") or str(result_dir)})
        if result.get("kind") == "quiz":
            result["editorial_version"] = self.checks[task_id].get("editorial_version", 1)
        if stale:
            result["ok"] = False
            result["success"] = None
            result["detail"] = "Исходники или попытка изменились во время проверки. Результат сохранён для старой версии; повторите проверку."
            result["message"] = result["detail"]
        try:
            result_dir.mkdir(parents=True, exist_ok=True)
            self._write_exercise_report(
                result=result,
                result_dir=result_dir,
                result_root=Path(result.get("workdir") or (result_dir / RESULT_PROJECT_DIRNAME)),
                unit=unit,
                ident=ident,
                track=track,
                attempt_id=attempt_id,
                phase=phase,
                task_id=task_id,
                source_fingerprint=before,
                expected_input_fingerprint=expected_input_fingerprint,
            )
            (result_dir / "job.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            result["exercise_report_error"] = "Не удалось сохранить структурированный отчёт задания."
        level = "transfer" if phase == "transfer" or unit.get("check_level") == "transfer" else "practice"
        if self.replay:
            result.update(replay_id=self.replay["replay_id"], level="replay")
            if (result.get("ok") and result.get("status") == STATUS_OK and not stale
                    and not result.get("skipped") and not (cancel_event and cancel_event.is_set())):
                # Only a replay of the first phase can supply fresh inputs to the second.
                if phase == "practice":
                    receipt = dict(job_id=job_id, source_attempt=attempt_id, fingerprint=before,
                                   unit_version=unit.get("version", 1), version=result["check_version"])
                    write_atomic(self.state_dir / "passed.json", json.dumps(receipt))
            return result
        with self.lock:
            data = self.load_progress()
            state = data["tracks"][track]
            data["last_device"] = result.get("device")
            if (self.checks.get(task_id, {}).get("kind") == "quiz"
                    and result.get("status") != STATUS_SKIPPED and not stale):
                history_key = f"{track}:{ident}"
                data.setdefault("quiz_history", {}).setdefault(history_key, {})[phase] = {
                    "task_id": task_id,
                    "editorial_version": self.checks.get(task_id, {}).get("editorial_version", 1),
                    "check_version": result.get("check_version", self.checks.get(task_id, {}).get("version", 1)),
                    "unit_version": unit.get("version", 1),
                    "attempt_id": attempt_id,
                    "ok": bool(result.get("ok")),
                    "diagnostics": result.get("diagnostics") or [],
                    "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            if (result.get("status") == STATUS_OK and result.get("ok") and not result.get("skipped") and not stale
                    and (not req or data["active_attempts"].get(f"{track}:{ident}") == attempt_id)
                    and not (cancel_event and cancel_event.is_set())):
                key = f"{track}:{ident}"
                data.get("superseded_quizzes", {}).pop(key, None)
                data.setdefault("verified_files", {})[key] = {
                    "task_id": task_id,
                    "editorial_version": self.checks.get(task_id, {}).get("editorial_version", 1),
                    "check_version": result.get("check_version", self.checks.get(task_id, {}).get("version", 1)),
                    "unit_version": unit.get("version", 1),
                    "input_fingerprint": before,
                    "result_id": job_id,
                    "phase": phase,
                    "attempt_id": attempt_id,
                    "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                if req:
                    credits.award(data, unit, attempt_id, data["verified_files"][key], code_only,
                                  self._practice_inputs(folder, unit))
                    mastered = not self._requirements(unit, data, key, track)["missing"]
                    level = "transfer" if mastered else "practice"
                skills = list(unit.get("skills") or [])
                if level == "practice":
                    if ident not in state["completed"]:
                        state["completed"].append(ident)
                    for skill in skills:
                        if skill not in state["practiced_skills"]:
                            state["practiced_skills"].append(skill)
                    if not unit.get("transfer_task") and unit.get("check_level") != "transfer":
                        if ident not in state["mastered"]:
                            state["mastered"].append(ident)
                        for skill in skills:
                            if skill not in state["mastered_skills"]:
                                state["mastered_skills"].append(skill)
                if level == "transfer" or (
                    level == "practice" and unit.get("check_level") == "transfer" and result.get("status") == STATUS_OK
                ):
                    if ident not in state["completed"]:
                        state["completed"].append(ident)
                    if ident not in state["mastered"]:
                        state["mastered"].append(ident)
                    for skill in skills:
                        if skill not in state["mastered_skills"]:
                            state["mastered_skills"].append(skill)
                        if skill not in state["practiced_skills"]:
                            state["practiced_skills"].append(skill)
                self.save_progress(data)
            elif result.get("status") == STATUS_SKIPPED:
                data["last_device"] = result.get("device")
                self.save_progress(data)
            elif self.checks.get(task_id, {}).get("kind") == "quiz" and not stale:
                self.save_progress(data)
            self._activity(
                "check_result",
                track=track,
                unit_id=ident,
                task_id=task_id,
                level=level,
                passed=bool(result.get("ok")),
            )
        result["level"] = level
        return result

    def _source_fingerprint(self, folder: Path, unit: dict[str, Any], *, exclude: str | None = None) -> str:
        if unit.get("category") in {"real", "independent"}:
            from .applied import current_signature
            return current_signature(self, folder, unit["id"])
        digest = hashlib.sha256()
        manifest = unit.get("project") or {}
        selected: dict[str, Path] = {}
        for rel in [*(manifest.get("editable_files") or []), *(manifest.get("support_files") or [])]:
            path = self._project_file(folder, str(rel))
            selected[str(rel).replace("\\", "/")] = path
        for pattern in manifest.get("input_patterns") or []:
            for path in manifest_glob(folder, str(pattern)):
                if not path.is_file() or is_link_or_junction(path) or has_link_component(folder, path):
                    continue
                rel = path.relative_to(folder).as_posix()
                selected[rel] = self._project_file(folder, rel)
        for rel, path in sorted(selected.items()):
            if rel == exclude:
                continue
            digest.update(rel.encode("utf-8"))
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"<missing>")
        return digest.hexdigest()

    def _data_fingerprint(self, folder: Path, unit: dict[str, Any]) -> str | None:
        """Fingerprint only declared data inputs, excluding editable parameters and outputs."""
        manifest = unit.get("project") or {}
        patterns = [str(pattern) for pattern in manifest.get("input_patterns") or []]
        if not patterns:
            return None
        selected: dict[str, Path] = {}
        for pattern in patterns:
            for path in manifest_glob(folder, pattern):
                if not path.is_file() or is_link_or_junction(path) or has_link_component(folder, path):
                    continue
                relative = path.relative_to(folder).as_posix()
                selected[relative] = self._project_file(folder, relative)
        if not selected:
            return None
        digest = hashlib.sha256()
        for rel, path in sorted(selected.items()):
            digest.update(rel.encode("utf-8"))
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"<missing>")
        return digest.hexdigest()

    def status(self) -> dict[str, Any]:
        data = self.load_progress()
        state = data["tracks"][data["track"]]
        units = self.list_units(data["track"])
        current = [u for u in units if not u["needs_recheck"]]
        nxt = next((u for u in units if u["needs_recheck"] or not u["mastered"]), None)
        return {
            "root": str(self.root),
            "track": data["track"],
            "completed": sum(bool(u["completed"]) and (not u["needs_recheck"] or
                             "practice" in u.get("requirements", {}).get("earned", {})) for u in units),
            "mastered": sum(bool(u["mastered"]) for u in current),
            "historical_mastered": len(state["mastered"]),
            "programme_revision": data.get("programme_revision", 1),
            "previous_programme": data.get("programme_history", {}).get(data["track"]),
            "total": len([u for u in self.units.values() if data["track"] in u["tracks"]]),
            "current_unit": state.get("current_unit"),
            "next_unit": nxt,
            "last_device": data.get("last_device"),
            "reset_at": data.get("reset_at", 0),
            "paths": self.path_budget(),
            "reference": reference_summary(),
        }

    def path_budget(self) -> dict[str, Any]:
        """Whether SmarTrain's deepest lesson files fit under this Learn root on Windows."""
        return path_budget(self.root, self.units, tracks=TRACKS)

    def doctor(self, *, prefetch: bool = False) -> dict[str, Any]:
        from smartrain.core.training.managed_model_resolver import (
            PINNED_MODELS,
            learn_model_cache_dir,
            managed_runtime_model,
            prefetch_learn_model,
            verified_cached_model,
        )
        from smartrain.services.learn.device_policy import doctor_device_report

        ultra = None
        try:
            import ultralytics

            ultra = getattr(ultralytics, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            ultra = f"error: {exc}"
        from smartrain.services.learn.export_dependencies import export_dependencies

        problems = []
        from smartrain.services.learn.catalog import validate_catalog_integrity

        problems.extend(validate_catalog_integrity())
        model_problems: list[str] = []
        model_report: list[dict[str, Any]] = []
        for name, spec in PINNED_MODELS.items():
            cached = verified_cached_model(name, self.root)
            runtime_model = managed_runtime_model(name) if cached is None else None
            prefetched_now = False
            if cached is None and runtime_model is None and prefetch:
                try:
                    cached = prefetch_learn_model(name, self.root)
                    prefetched_now = True
                except Exception as exc:  # noqa: BLE001 - expose download failures as doctor diagnostics
                    model_problems.append(f"{name}: {exc}")
            model_report.append({
                "name": name,
                "version": spec["version"],
                "license": spec["license"],
                "available": cached is not None or runtime_model is not None,
                "source": "learn-cache" if cached is not None else (
                    "managed-runtime" if runtime_model is not None else None
                ),
                "path": str(cached or runtime_model or (learn_model_cache_dir(self.root) / name)),
                "sha256": spec["sha256"],
                "prefetched": prefetched_now,
            })
        paths = self.path_budget()
        return {
            "python": sys_version(),
            "smartrain_learn_root": str(self.root),
            "ultralytics": ultra,
            "optional_dependencies": export_dependencies(),
            "models": model_report,
            "model_problems": model_problems,
            "device": doctor_device_report(),
            "catalog_problems": problems,
            "paths": paths,
            "ok": not problems and not model_problems and paths["ok"],
        }

    def set_activity_enabled(self, enabled: bool) -> dict[str, Any]:
        """Turn the local pilot journal on or off; nothing is recorded unless a teacher enables it."""
        with self.lock:
            data = self.load_progress()
            data["activity_enabled"] = bool(enabled)
            self.save_progress(data)
        return {"activity_enabled": bool(enabled), "journal": str(self.activity_journal.path),
                "events": self.activity_journal.count()}

    def record_activity(self, event: str, **fields: Any) -> None:
        self._activity(event, **fields)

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
