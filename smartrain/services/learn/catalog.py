"""Course catalog and checks loading/validation."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from typing import Any

from smartrain.services.learn.resources import course_resource

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore

_ID = re.compile(r"^[a-z0-9_]+$")
_CATEGORIES = {"ultralytics", "smartrain", "lab", "project"}
_TRACKS = {"operator", "engineer"}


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
        if ident in checks:
            raise CatalogError(f"duplicate check id {ident}")
        checks[ident] = item
    return checks


def validate_catalog_integrity() -> list[str]:
    """Return list of problems; empty means OK."""
    problems: list[str] = []
    _, units = load_catalog()
    checks = load_checks()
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
        source = unit["source"]
        starter = unit["starter"]
        from smartrain.services.learn.resources import course_resource_path

        if not course_resource_path(source).is_file():
            problems.append(f"{unit['id']}: missing source {source}")
        starter_path = course_resource_path(starter)
        if not starter_path.exists():
            problems.append(f"{unit['id']}: missing starter {starter}")
    return problems


def clear_catalog_cache() -> None:
    load_catalog.cache_clear()
    load_checks.cache_clear()
