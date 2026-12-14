"""Filesystem link checks shared by learn project and result readers."""

from __future__ import annotations

import stat
from pathlib import Path


def is_link_or_junction(path: Path) -> bool:
    """Detect symbolic links and Windows reparse-point junctions."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction):
        try:
            if is_junction():
                return True
        except OSError:
            return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def has_link_component(root: Path, path: Path) -> bool:
    """Return true if path escapes root lexically or crosses a link component."""
    root = Path(root)
    path = Path(path)
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    current = root
    if is_link_or_junction(current):
        return True
    for part in relative.parts:
        current = current / part
        if is_link_or_junction(current):
            return True
    return False


def manifest_glob(root: Path, pattern: str):
    """Keep recursive manifest patterns consistent on Python 3.10 through 3.13."""
    normalized = str(pattern).replace("\\", "/")
    # Before Python 3.13 a trailing ** yields directories only, excluding inputs.
    if normalized == "**" or normalized.endswith("/**"):
        normalized += "/*"
    return root.glob(normalized)
