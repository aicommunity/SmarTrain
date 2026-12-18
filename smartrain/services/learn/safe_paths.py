"""Filesystem link checks shared by learn project and result readers."""

from __future__ import annotations

import stat
from pathlib import Path


def is_link_or_junction(path: Path) -> bool:
    """Detect symbolic links and Windows reparse-point junctions."""
    # lstat reports both the POSIX link type and the Windows reparse
    # attribute. Avoid three separate OS queries per path component.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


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
