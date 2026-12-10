"""Load packaged course resources."""

from __future__ import annotations

from importlib import resources
from pathlib import Path, PurePosixPath


def course_root() -> Path:
    return Path(str(resources.files("smartrain"))).joinpath("courses")


def course_resource(relative: str) -> str:
    path = course_root().joinpath(*relative.replace("\\", "/").split("/"))
    return path.read_text(encoding="utf-8")


def course_resource_bytes(relative: str) -> bytes:
    path = course_root().joinpath(*relative.replace("\\", "/").split("/"))
    return path.read_bytes()


def course_asset_bytes(relative: str) -> bytes:
    """Read a public course illustration, never an arbitrary packaged resource."""
    normalized = relative.replace("\\", "/")
    requested = PurePosixPath(normalized)
    if requested.is_absolute() or not requested.parts or any(part in {"", ".", ".."} for part in requested.parts):
        raise ValueError("invalid course asset path")
    if (len(requested.parts) < 2 or requested.parts[0] != "illustrations"
            or requested.suffix.casefold() not in {".svg", ".png", ".jpg", ".jpeg", ".webp"}):
        raise ValueError("only public illustration files can be served")
    root = course_root().resolve()
    path = root.joinpath(*requested.parts).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("invalid course asset path") from None
    if not path.is_file():
        raise FileNotFoundError(normalized)
    return path.read_bytes()


def course_resource_path(relative: str) -> Path:
    return course_root().joinpath(*relative.replace("\\", "/").split("/"))


def ui_resource(name: str) -> str:
    return Path(str(resources.files("smartrain"))).joinpath("learn_ui", name).read_text(encoding="utf-8")
