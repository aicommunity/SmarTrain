"""Course catalog and checks loading/validation."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from smartrain.services.learn.lesson_markup import glossary_refs, image_refs, parse_glossary, prose_length
from smartrain.services.learn.resources import course_resource, course_resource_path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_ID = re.compile(r"^[a-z0-9_]+$")
_CATEGORIES = {"foundations", "ultralytics", "smartrain", "lab", "project", "real", "independent"}
_TRACKS = {"operator", "engineer"}
# Sections every lesson must keep; the rest of the structure is up to the author.
_LESSON_SECTIONS = (
    "Зачем это нужно",
    "Практика",
    "Ожидаемый результат",
    "Типичные ошибки",
)
_HINTS_SECTION = "Подсказки"
_IMAGE_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".webp"}

# Content quality gates (see docs/ru/learn/audit-2026-12.md, section 1.4).
QUALITY_GATES_ENABLED = True
MIN_PROSE_CHARS = {"foundations": 8000, "ultralytics": 5000, "smartrain": 4200, "lab": 4500,
                   "project": 4000, "real": 4200, "independent": 4200}
MIN_PROSE_CHARS_BY_UNIT = {"st_02_scan": 6000, "st_04_train_cli": 6000}
MIN_ILLUSTRATIONS = 2
MIN_QUIZ_OPTIONS = 3
FOUNDATION_QUIZ_IDS = {
    "ml_01_neural_networks_practice",
    "ml_01b_training_practice",
    "ml_02_vision_tasks_practice",
    "yolo_01_overview_practice",
}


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
    shared = unit.get("shared_illustrations", [])
    if not isinstance(shared, list) or not all(isinstance(item, str) for item in shared):
        raise CatalogError(f"{source}: unit {ident} shared_illustrations must be a list of paths")
    demos = unit.get("demos", [])
    if (not isinstance(demos, list) or not all(isinstance(item, str) for item in demos)
            or len(set(demos)) != len(demos)
            or any(item != "yolo_info" or ident != "yolo_01_overview" for item in demos)):
        raise CatalogError(f"{source}: unit {ident} declares an unsupported or duplicate demonstration")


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
def load_glossary() -> dict[str, dict[str, str]]:
    try:
        text = course_resource("glossary.toml")
    except FileNotFoundError:
        return {}
    try:
        return parse_glossary(text)
    except ValueError as exc:
        raise CatalogError(f"glossary.toml: {exc}") from exc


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
        version = item.get("version", 1)
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise CatalogError(f"check {ident} version must be a positive integer")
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
                if not str(question.get("explanation") or "").strip():
                    raise CatalogError(f"quiz question {question['id']} needs an explanation")
            stimuli = item.get("stimuli") or []
            if not isinstance(stimuli, list):
                raise CatalogError(f"quiz check {ident} stimuli must be a list")
            stimulus_ids: set[str] = set()
            for stimulus in stimuli:
                if not isinstance(stimulus, dict) or not all(
                    str(stimulus.get(field) or "").strip() for field in ("id", "image", "alt")
                ):
                    raise CatalogError(f"quiz check {ident} has an incomplete stimulus")
                stimulus_id = str(stimulus["id"])
                if stimulus_id in stimulus_ids:
                    raise CatalogError(f"quiz check {ident} has duplicate stimulus id {stimulus_id}")
                stimulus_ids.add(stimulus_id)
                image = str(stimulus["image"]).replace("\\", "/")
                parts = image.split("/")
                if (parts[0] != "illustrations" or ".." in parts
                        or PurePosixPath(image).suffix.lower() not in _IMAGE_SUFFIXES
                        or not course_resource_path(image).is_file()):
                    raise CatalogError(f"quiz check {ident} has invalid stimulus image {image!r}")
                table = stimulus.get("table")
                if not isinstance(table, dict) or not str(table.get("caption") or "").strip():
                    raise CatalogError(f"quiz stimulus {stimulus_id} needs an accessible table")
                columns, rows = table.get("columns"), table.get("rows")
                if (not isinstance(columns, list) or not columns
                        or not isinstance(rows, list) or not rows
                        or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)):
                    raise CatalogError(f"quiz stimulus {stimulus_id} has an invalid accessible table")
            for question in questions:
                stimulus_id = question.get("stimulus_id")
                if stimulus_id and stimulus_id not in stimulus_ids:
                    raise CatalogError(
                        f"quiz question {question['id']} references unknown stimulus {stimulus_id!r}"
                    )
            if ident in FOUNDATION_QUIZ_IDS:
                if len(questions) != 6:
                    raise CatalogError(f"foundation quiz {ident} must contain six questions")
                if any(len(question.get("options") or []) != 4 for question in questions):
                    raise CatalogError(f"foundation quiz {ident} questions must have four options")
        if ident in checks:
            raise CatalogError(f"duplicate check id {ident}")
        checks[ident] = item
    return checks


def _model_requirement_problems(unit: dict[str, Any], pinned: dict[str, Any]) -> list[str]:
    """A lesson whose starter loads a pinned model must say so, so the UI can offer to prepare it."""
    declared = unit.get("requires_models") or []
    if not isinstance(declared, list):
        return [f"{unit['id']}: requires_models must be a list"]
    problems = [f"{unit['id']}: requires_models names an unknown model {name}"
                for name in declared if str(name).casefold() not in pinned]
    starter = unit.get("starter")
    if starter:
        root = course_resource_path(str(starter))
        sources = [root] if root.is_file() else list(root.rglob("*.py")) if root.is_dir() else []
        text = "\n".join(path.read_text(encoding="utf-8") for path in sources
                         if path.suffix == ".py" and "__pycache__" not in path.parts)
        for name in pinned:
            if (name in text or (name == "yolo11n.pt" and "starting_weights(" in text)) and name not in declared:
                problems.append(f"{unit['id']}: starter loads {name}; declare it in requires_models")
    return problems


def validate_catalog_integrity() -> list[str]:
    """Return list of problems; empty means OK."""
    problems: list[str] = []
    try:
        _, units = load_catalog()
        checks = load_checks()
        glossary = load_glossary()
    except (CatalogError, OSError) as exc:
        return [str(exc)]
    illustration_users: dict[str, list[str]] = {}
    from smartrain.core.training.managed_model_resolver import PINNED_MODELS

    for unit in units.values():
        problems.extend(_model_requirement_problems(unit, PINNED_MODELS))
        from .practice import FUNCTIONS
        if unit["id"] in FUNCTIONS:
            spec = unit.get("programming") or {}
            if (spec.get("functions") != FUNCTIONS[unit["id"]] or spec.get("version") != 1
                    or spec.get("file") != "solution.py" or "solution.py" not in unit["project"]["editable_files"]
                    or any(checks.get(unit[k], {}).get("programming_unit") != unit["id"]
                           for k in ("task", "transfer_task"))):
                problems.append(f"{unit['id']}: проверьте контракт задания по Python")
        self_check = unit.get("self_check")
        if self_check:
            if self_check not in checks:
                problems.append(f"{unit['id']}: self_check={self_check} not in checks.toml")
            elif checks[self_check].get("kind") != "quiz":
                problems.append(f"{unit['id']}: self_check must be a quiz check")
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
        if not course_resource_path(source).is_file():
            problems.append(f"{unit['id']}: missing source {source}")
        else:
            lesson = course_resource(source)
            title_match = re.search(r"(?m)^#\s+(.+?)\s*$", lesson)
            if not title_match or title_match.group(1) != unit["title"]:
                problems.append(f"{unit['id']}: lesson heading must match catalog title {unit['title']!r}")
            problems.extend(_lesson_problems(unit, lesson, glossary, checks, illustration_users))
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
            for phase, rel in (project.get("default_by_phase") or {}).items():
                if phase not in {"practice", "transfer"} or rel not in editable:
                    problems.append(f"{unit['id']}: invalid phase default {phase}: {rel}")
            generated = project.get("generated_files") or []
            if not isinstance(generated, list) or any(rel not in editable for rel in generated):
                problems.append(f"{unit['id']}: project.generated_files must list editable files")
                generated = []
            for rel in editable:
                path = safe_project_path(rel, "editable_files")
                # Files written when the lesson folder is prepared (generated data) are not in the starter.
                if path is not None and rel not in generated and not path.is_file():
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
        for field in ("input_patterns", "check_clean_paths", "support_files"):
            values = project.get(field, [])
            if not isinstance(values, list):
                problems.append(f"{unit['id']}: project.{field} must be a list")
                continue
            for value in values:
                if (not isinstance(value, str) or not value
                        or PurePosixPath(value.replace("\\", "/")).is_absolute()
                        or ".." in value.replace("\\", "/").split("/")):
                    problems.append(f"{unit['id']}: unsafe project.{field} value {value!r}")
    if QUALITY_GATES_ENABLED:
        for image, users in sorted(illustration_users.items()):
            owners = [ident for ident in users if image not in (units[ident].get("shared_illustrations") or [])]
            if len(owners) > 1:
                problems.append(f"illustration {image} is reused by {', '.join(owners)}; "
                                "declare it in shared_illustrations if reuse is intended")
    return problems


def _lesson_problems(
    unit: dict[str, Any], lesson: str, glossary: dict[str, dict[str, str]],
    checks: dict[str, dict[str, Any]], illustration_users: dict[str, list[str]],
) -> list[str]:
    from smartrain.services.learn.resources import course_resource_path

    ident = unit["id"]
    problems: list[str] = []
    headings = set(re.findall(r"(?m)^##\s+(.+?)\s*$", lesson))
    required = list(_LESSON_SECTIONS) + ([] if unit.get("hints") else [_HINTS_SECTION])
    for section in required:
        if section not in headings:
            problems.append(f"{ident}: lesson missing section {section}")
    images = image_refs(lesson)
    if not images:
        problems.append(f"{ident}: lesson has no illustration")
    for alt, image in images:
        parts = image.replace("\\", "/").split("/")
        if not image.startswith("illustrations/") or ".." in parts:
            problems.append(f"{ident}: illustration must be a local course asset: {image}")
            continue
        if PurePosixPath(image).suffix.lower() not in _IMAGE_SUFFIXES:
            problems.append(f"{ident}: unsupported illustration format: {image}")
        if not course_resource_path(image).is_file():
            problems.append(f"{ident}: missing illustration {image}")
        if not alt.strip():
            problems.append(f"{ident}: illustration needs alt text: {image}")
        illustration_users.setdefault(image, [])
        if ident not in illustration_users[image]:
            illustration_users[image].append(ident)
    for ref in glossary_refs(lesson):
        if ref not in glossary:
            problems.append(f"{ident}: unknown glossary term [[{ref}]]")
    if QUALITY_GATES_ENABLED:
        minimum = max(
            MIN_PROSE_CHARS.get(unit.get("category", ""), 0),
            MIN_PROSE_CHARS_BY_UNIT.get(ident, 0),
        )
        length = prose_length(lesson)
        if length < minimum:
            problems.append(f"{ident}: lesson prose is {length} chars, expected at least {minimum}")
        distinct = {path for _, path in images}
        if len(distinct) < MIN_ILLUSTRATIONS:
            problems.append(f"{ident}: lesson needs at least {MIN_ILLUSTRATIONS} distinct illustrations")
        for key in ("task", "transfer_task", "self_check"):
            check = checks.get(str(unit.get(key) or ""))
            if not check or check.get("kind") != "quiz":
                continue
            for question in check.get("questions") or []:
                if len(question.get("options") or []) < MIN_QUIZ_OPTIONS:
                    problems.append(f"{ident}: quiz question {question.get('id')} needs "
                                    f"at least {MIN_QUIZ_OPTIONS} options")
    return problems


def clear_catalog_cache() -> None:
    load_catalog.cache_clear()
    load_checks.cache_clear()
    load_glossary.cache_clear()
