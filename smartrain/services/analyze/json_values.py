"""Narrow optional nested JSON values before reading report fields."""

from typing import Any


def json_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def json_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []
