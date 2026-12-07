"""Load packaged course resources."""

from __future__ import annotations

from importlib import resources
from pathlib import Path


def course_root() -> Path:
    return Path(resources.files("smartrain")).joinpath("courses")


def course_resource(relative: str) -> str:
    path = course_root().joinpath(*relative.replace("\\", "/").split("/"))
    return path.read_text(encoding="utf-8")


def course_resource_bytes(relative: str) -> bytes:
    path = course_root().joinpath(*relative.replace("\\", "/").split("/"))
    return path.read_bytes()


def course_resource_path(relative: str) -> Path:
    return course_root().joinpath(*relative.replace("\\", "/").split("/"))


def ui_resource(name: str) -> str:
    return Path(resources.files("smartrain")).joinpath("learn_ui", name).read_text(encoding="utf-8")
