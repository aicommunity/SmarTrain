"""Общие пути и чтение payload.toml для скриптов сборки установщика."""

import hashlib
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]          # корень репозитория
INSTALLER = ROOT / "installer"
CACHE = INSTALLER / ".cache"                        # скачанные артефакты (не в git)
WORK = INSTALLER / ".cache" / "work"                # промежуточные файлы сборки
DIST = INSTALLER / "dist"                           # готовые установщики (не в git)
ARTIFACT_CACHE = CACHE / "artifacts"


def load_manifest():
    with open(INSTALLER / "payload.toml", "rb") as f:
        return tomllib.load(f)


def artifacts(manifest):
    """Pinned external files that are shared by all profiles."""
    items = []
    for key, kind in (("python", "python"), ("model_yolo11n", "model"), ("vcredist", "prerequisite")):
        value = dict(manifest[key])
        value["kind"] = kind
        value["id"] = key
        value.setdefault("mirror", value["file"])
        items.append(value)
    return items


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_relative(value):
    """Normalize a manifest/archive path and reject absolute or traversal paths."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("path must be a non-empty relative string")
    normalized = value.replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(value)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError(f"unsafe relative path: {value!r}")
    return Path(*posix.parts)


def say(*args):
    print(*args, flush=True)


def fail(message):
    print(f"ОШИБКА: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)
