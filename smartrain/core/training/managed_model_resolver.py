"""Resolve model names shipped with a managed SmarTrain runtime without networking."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

RUNTIME_MANIFEST_ENV = "SMARTRAIN_RUNTIME_MANIFEST"


@lru_cache(maxsize=8)
def _load_manifest(path_text: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns  # part of the cache key so runtime upgrades invalidate stale contents
    path = Path(path_text)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def managed_runtime_manifest() -> tuple[Path, dict[str, Any]] | None:
    configured = (os.environ.get(RUNTIME_MANIFEST_ENV) or "").strip()
    if not configured:
        return None
    path = Path(configured).expanduser().resolve()
    try:
        stat = path.stat()
    except OSError:
        return None
    manifest = _load_manifest(str(path), stat.st_mtime_ns)
    if not manifest:
        return None
    runtime_root = Path(str(manifest.get("runtime_root") or path.parent)).resolve()
    return runtime_root, manifest


def resolve_managed_model(spec: str | os.PathLike[str] | None) -> str | None:
    """Return a user/local/bundled file path when it exists; otherwise keep the old model spec.

    The caller still owns normal aliases and remote model names. An explicit path or a file in the
    current project always takes precedence over a registered packaged checkpoint.
    """
    if spec is None:
        return None
    raw = os.fspath(spec).strip()
    if not raw:
        return raw

    explicit = Path(raw).expanduser()
    if explicit.is_file():
        return str(explicit.resolve())
    if explicit.is_absolute() or "/" in raw or "\\" in raw:
        return raw

    local = Path.cwd() / raw
    if local.is_file():
        return str(local.resolve())

    managed = managed_runtime_manifest()
    if managed is None:
        return raw
    runtime_root, manifest = managed
    models = manifest.get("models")
    if not isinstance(models, dict):
        return raw
    registered = models.get(Path(raw).name.casefold())
    if not isinstance(registered, str) or not registered.strip():
        return raw
    relative = PurePosixPath(registered.replace("\\", "/"))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        return raw
    candidate = runtime_root.joinpath(*relative.parts)
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(runtime_root)
    except (OSError, ValueError):
        return raw
    return str(resolved) if resolved.is_file() else raw


def managed_compute_profile() -> str | None:
    managed = managed_runtime_manifest()
    if managed is None:
        return None
    profile = str(managed[1].get("compute_profile") or "").strip().casefold()
    return profile if profile in {"cpu", "cuda"} else None


def configure_managed_runtime() -> None:
    """Set per-user Ultralytics defaults once for launcher-managed processes."""
    if managed_runtime_manifest() is None:
        return
    local_app_data = os.environ.get("LOCALAPPDATA")
    config_dir = Path(os.environ.get("YOLO_CONFIG_DIR") or
                      (Path(local_app_data) / "SmarTrain" / "ultralytics" if local_app_data else
                       Path.home() / "AppData" / "Local" / "SmarTrain" / "ultralytics"))
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["YOLO_AUTOINSTALL"] = "False"
    settings_file = config_dir / "settings.json"
    if settings_file.exists():
        return
    # Import the pinned runtime's SettingsManager to create a complete versioned settings file.
    # Only the first managed launch writes these defaults; later user settings are left intact.
    from ultralytics.utils import SETTINGS

    SETTINGS.update({"sync": False, "clearml": False})
