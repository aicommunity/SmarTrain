"""Course catalog and checks loading/validation."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from smartrain.services.learn.resources import course_resource

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore

_ID = re.compile(r"^[a-z0-9_]+$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_CATEGORIES = {"foundations", "ultralytics", "smartrain", "lab", "project"}
_TRACKS = {"operator", "engineer"}
_LESSON_SECTIONS = (
    "Зачем это нужно",
    "Теория",
    "Схема",
    "Пошагово",
    "Глубже: как это устроено",
    "Практика",
    "Ожидаемый результат",
    "Типичные ошибки",
    "Подсказки",
)


class CatalogError(ValueError):
    pass


def _loads(relative: str) -> dict[str, Any]:
    return tomllib.loads(course_resource(relative))


def _validate_unit(unit: dict[str, Any], *, source: str) -> None:
    ident = unit.get("id")
    if not isinstance(ident, str) or not _ID.fullmatch(ident):
        raise CatalogError(f"{source}: invalid unit id {ident!r}")
    for key in ("title", "objective", "source", "starter", "task"):
        if not str(unit.get(key) or "").strip():
            raise CatalogError(f"{source}: unit {ident} missing {key}")
    category = unit.get("category")
    if category not in _CATEGORIES:
        raise CatalogError(f"{source}: unit {ident} bad category {category!r}")
    tracks = unit.get("tracks") or []
    if not isinstance(tracks, list) or not tracks or set(tracks) - _TRACKS:
        raise CatalogError(f"{source}: unit {ident} bad tracks {tracks!r}")
    if "operator_intro" not in unit or "engineer_intro" not in unit:
        raise CatalogError(f"{source}: unit {ident} needs operator_intro and engineer_intro")


@lru_cache(maxsize=1)
def load_catalog() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    raw = _loads("catalog.toml")
    try:
        labs = _loads("labs.toml")
    except FileNotFoundError:
        labs = {"units": []}
    units_list = list(raw.get("units") or [])
    units_list.extend(labs.get("units") or [])
    skill_names = dict(raw.get("skill_names") or {})
    skill_names.update(labs.get("skill_names") or {})
    units: dict[str, dict[str, Any]] = {}
    for unit in units_list:
        if not isinstance(unit, dict):
            raise CatalogError("unit entry must be a table")
        _validate_unit(unit, source="catalog")
        ident = unit["id"]
        if ident in units:
            raise CatalogError(f"duplicate unit id {ident}")
        units[ident] = unit
    data = {
        "schema_version": int(raw.get("schema_version") or 1),
        "skill_names": skill_names,
        "units": list(units.values()),
    }
    return data, units


@lru_cache(maxsize=1)
def load_checks() -> dict[str, dict[str, Any]]:
    raw = _loads("checks.toml")
    checks: dict[str, dict[str, Any]] = {}
    for item in raw.get("checks") or []:
        if not isinstance(item, dict):
            raise CatalogError("check entry must be a table")
        ident = item.get("id")
        if not isinstance(ident, str) or not _ID.fullmatch(ident):
            raise CatalogError(f"invalid check id {ident!r}")
        if not item.get("kind"):
            raise CatalogError(f"check {ident} missing kind")
        if item.get("kind") == "quiz":
            questions = item.get("questions")
            if not isinstance(questions, list) or not questions:
                raise CatalogError(f"quiz check {ident} must declare questions")
            question_ids: set[str] = set()
            for question in questions:
                if not isinstance(question, dict) or not question.get("id") or not question.get("prompt"):
                    raise CatalogError(f"quiz check {ident} has an incomplete question")
                if question["id"] in question_ids:
                    raise CatalogError(f"quiz check {ident} has duplicate question id {question['id']}")
                question_ids.add(question["id"])
                options = question.get("options")
                if not isinstance(options, list) or len(options) < 2:
                    raise CatalogError(f"quiz question {question['id']} needs at least two options")
                option_ids = [option.get("id") for option in options if isinstance(option, dict)]
                if len(option_ids) != len(options) or len(set(option_ids)) != len(option_ids):
                    raise CatalogError(f"quiz question {question['id']} has invalid option IDs")
                if question.get("correct") not in option_ids:
                    raise CatalogError(f"quiz question {question['id']} correct answer is not an option")
        if ident in checks:
            raise CatalogError(f"duplicate check id {ident}")
        checks[ident] = item
    return checks


def validate_catalog_integrity() -> list[str]:
    """Return list of problems; empty means OK."""
    problems: list[str] = []
    try:
        _, units = load_catalog()
        checks = load_checks()
    except (CatalogError, OSError) as exc:
        return [str(exc)]
    for unit in units.values():
        for key in ("task", "transfer_task"):
            task_id = unit.get(key)
            if not task_id:
                if key == "transfer_task" and unit.get("check_level") == "transfer":
                    continue
                if key == "transfer_task":
                    continue
                problems.append(f"{unit['id']}: missing {key}")
                continue
            if task_id not in checks:
                problems.append(f"{unit['id']}: {key}={task_id} not in checks.toml")
            elif isinstance(unit.get("project"), dict):
                interaction = unit["project"].get("interaction")
                is_quiz_check = checks[task_id].get("kind") == "quiz"
                if interaction == "quiz" and not is_quiz_check:
                    problems.append(f"{unit['id']}: quiz interaction must use a quiz check for {key}")
                if interaction == "code" and is_quiz_check:
                    problems.append(f"{unit['id']}: code interaction cannot use a quiz check for {key}")
        source = unit["source"]
        starter = unit["starter"]
        from smartrain.services.learn.resources import course_resource_path

        if not course_resource_path(source).is_file():
            problems.append(f"{unit['id']}: missing source {source}")
        else:
            lesson = course_resource(source)
            title_match = re.search(r"(?m)^#\s+(.+?)\s*$", lesson)
            if not title_match or title_match.group(1) != unit["title"]:
                problems.append(f"{unit['id']}: lesson heading must match catalog title {unit['title']!r}")
            headings = set(re.findall(r"(?m)^##\s+(.+?)\s*$", lesson))
            for section in _LESSON_SECTIONS:
                if section not in headings:
                    problems.append(f"{unit['id']}: lesson missing section {section}")
            images = _IMAGE_RE.findall(lesson)
            if not images:
                problems.append(f"{unit['id']}: lesson has no illustration")
            for image in images:
                if not image.startswith("illustrations/") or ".." in image.replace("\\", "/").split("/"):
                    problems.append(f"{unit['id']}: illustration must be a local course asset: {image}")
                elif not course_resource_path(image).is_file():
                    problems.append(f"{unit['id']}: missing illustration {image}")
        starter_path = course_resource_path(starter)
        if not starter_path.exists():
            problems.append(f"{unit['id']}: missing starter {starter}")
            continue

        project = unit.get("project")
        if not isinstance(project, dict):
            problems.append(f"{unit['id']}: missing project manifest")
            continue
        interaction = project.get("interaction")
        if interaction not in {"code", "quiz"}:
            problems.append(f"{unit['id']}: project.interaction must be code or quiz")
        editable = project.get("editable_files")
        if not isinstance(editable, list):
            problems.append(f"{unit['id']}: project.editable_files must be a list")
            editable = []

        def safe_project_path(value: Any, label: str) -> Path | None:
            if not isinstance(value, str) or not value:
                problems.append(f"{unit['id']}: project.{label} must be a relative path")
                return None
            posix = PurePosixPath(value.replace("\\", "/"))
            if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
                problems.append(f"{unit['id']}: unsafe project path {value!r}")
                return None
            base = starter_path.parent if starter_path.is_file() else starter_path
            return base.joinpath(*posix.parts)

        if interaction == "code":
            default_path = safe_project_path(project.get("default_file"), "default_file")
            if default_path is not None and not default_path.is_file():
                problems.append(f"{unit['id']}: missing default file {project.get('default_file')}")
            if not editable:
                problems.append(f"{unit['id']}: code project must declare editable_files")
            for rel in editable:
                path = safe_project_path(rel, "editable_files")
                if path is not None and not path.is_file():
                    problems.append(f"{unit['id']}: missing editable file {rel}")
            if project.get("default_file") not in editable:
                problems.append(f"{unit['id']}: default_file must be in editable_files")
        elif editable:
            problems.append(f"{unit['id']}: quiz projects cannot declare editable_files")

        run = project.get("run")
        if not isinstance(run, dict) or run.get("kind") not in {"none", "python", "cli"}:
            problems.append(f"{unit['id']}: project.run.kind must be none, python, or cli")
        elif run["kind"] == "python":
            target = safe_project_path(run.get("target"), "run.target")
            if target is not None and not target.is_file():
                problems.append(f"{unit['id']}: missing run target {run.get('target')}")
        elif run["kind"] == "cli" and not run.get("args"):
            problems.append(f"{unit['id']}: cli run must declare args")
        elif run["kind"] == "cli" and (
            not isinstance(run.get("args"), list) or not all(isinstance(arg, str) for arg in run["args"])
        ):
            problems.append(f"{unit['id']}: cli args must be a list of strings")
        if interaction == "quiz" and isinstance(run, dict) and run.get("kind") != "none":
            problems.append(f"{unit['id']}: quiz project cannot run code")
        if interaction == "code" and isinstance(run, dict) and run.get("kind") == "none":
            problems.append(f"{unit['id']}: code project must declare a run action")
        for pattern in project.get("artifact_patterns") or []:
            if not isinstance(pattern, str) or not pattern or PurePosixPath(pattern.replace("\\", "/")).is_absolute() \
                    or ".." in pattern.replace("\\", "/").split("/"):
                problems.append(f"{unit['id']}: unsafe artifact pattern {pattern!r}")
    return problems


def clear_catalog_cache() -> None:
    load_catalog.cache_clear()
    load_checks.cache_clear()
