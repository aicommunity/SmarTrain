"""Resolve model names shipped with a managed SmarTrain runtime without networking."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

RUNTIME_MANIFEST_ENV = "SMARTRAIN_RUNTIME_MANIFEST"
LEARN_ROOT_ENV = "SMART_TRAIN_LEARN_ROOT"

# Keep this pin in sync with installer/payload.toml. The Learn cache is user data,
# so every read and downloaded file is checked before Ultralytics can open it.
PINNED_MODELS: dict[str, dict[str, Any]] = {
    "yolo11n.pt": {
        "version": "ultralytics-assets-v8.3.0",
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "size": 5_613_764,
        "license": "AGPL-3.0",
    },
}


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

    runtime_model = managed_runtime_model(Path(raw).name)
    if runtime_model is not None:
        return str(runtime_model)
    cached = resolve_learn_cached_model(raw)
    if cached:
        return cached
    if os.environ.get(LEARN_ROOT_ENV) and raw.casefold() in PINNED_MODELS:
        raise FileNotFoundError(f"Модель {raw} не подготовлена. Выполните smartrain learn doctor --prefetch "
                                "или нажмите «Подготовить модель» в Learn.")
    return raw


def managed_runtime_model(name: str) -> Path | None:
    """Return a registered, in-root runtime model when its pinned hash is valid."""
    managed = managed_runtime_manifest()
    if managed is None:
        return None
    runtime_root, manifest = managed
    models = manifest.get("models")
    spec = PINNED_MODELS.get(Path(name).name.casefold())
    if not isinstance(models, dict) or spec is None:
        return None
    registered = models.get(Path(name).name.casefold())
    if not isinstance(registered, str) or not registered.strip():
        return None
    relative = PurePosixPath(registered.replace("\\", "/"))
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        return None
    candidate = runtime_root.joinpath(*relative.parts)
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(runtime_root)
        if resolved.stat().st_size != int(spec["size"]) or _sha256_file(resolved) != spec["sha256"]:
            return None
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def learn_model_cache_dir(learn_root: str | os.PathLike[str] | None = None) -> Path:
    """Return the shared Learn model cache outside individual project attempts."""
    configured = os.fspath(learn_root) if learn_root is not None else (os.environ.get(LEARN_ROOT_ENV) or "")
    root = Path(configured).expanduser() if configured else Path.cwd() / "SmarTrain-Learn"
    return root.resolve() / ".smartrain-learn" / "assets" / "models"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_cached_model(name: str, learn_root: str | os.PathLike[str] | None = None) -> Path | None:
    """Return a pinned cache file only when both size and SHA-256 match."""
    spec = PINNED_MODELS.get(Path(name).name.casefold())
    if spec is None:
        return None
    path = learn_model_cache_dir(learn_root) / Path(name).name
    try:
        if path.stat().st_size != int(spec["size"]) or _sha256_file(path) != spec["sha256"]:
            return None
    except OSError:
        return None
    return path.resolve()


def resolve_learn_cached_model(spec: str | os.PathLike[str],
                               learn_root: str | os.PathLike[str] | None = None) -> str | None:
    """Resolve a known model name from the verified per-user Learn cache."""
    if learn_root is None and not (os.environ.get(LEARN_ROOT_ENV) or "").strip():
        return None
    raw = os.fspath(spec).strip()
    if not raw or Path(raw).is_absolute() or "/" in raw or "\\" in raw:
        return None
    cached = verified_cached_model(Path(raw).name, learn_root)
    return str(cached) if cached is not None else None


def prefetch_learn_model(name: str, learn_root: str | os.PathLike[str] | None = None,
                         *, timeout: float = 30.0, cancel_event=None, progress_callback=None) -> Path:
    """Download one pinned Learn model to a temporary file and atomically cache it."""
    key = Path(name).name.casefold()
    spec = PINNED_MODELS.get(key)
    if spec is None:
        raise ValueError(f"Нет закреплённой модели {name!r}")
    existing = verified_cached_model(key, learn_root)
    if existing is not None:
        return existing
    target_dir = learn_model_cache_dir(learn_root)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / key
    if target.exists():
        raise ValueError(f"Кэш {target} существует, но не проходит проверку SHA-256; удалите или переименуйте его вручную")
    temporary_path: Path | None = None
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(str(spec["url"]), timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(prefix=f".{key}.", suffix=".part", dir=target_dir,
                                             delete=False) as output:
                temporary_path = Path(output.name)
                for chunk in iter(lambda: response.read(64 * 1024), b""):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Подготовка модели отменена")
                    total += len(chunk)
                    if total > int(spec["size"]):
                        raise ValueError(f"Загруженная модель больше ожидаемого размера {spec['size']} байт")
                    digest.update(chunk)
                    output.write(chunk)
                    if progress_callback is not None:
                        progress_callback(total, int(spec["size"]))
                output.flush()
                os.fsync(output.fileno())
        if total != int(spec["size"]) or digest.hexdigest() != spec["sha256"]:
            raise ValueError("Загруженная модель не прошла проверку размера и SHA-256")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Подготовка модели отменена")
        os.replace(temporary_path, target)
        temporary_path = None
        return target.resolve()
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass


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
    # YOLO_CONFIG_DIR is the parent of the Ultralytics settings directory.
    # Keep this in sync with the pinned runtime and UserData.Ensure.
    settings_file = config_dir / "Ultralytics" / "settings.json"
    # Ultralytics ignores a settings.json directly in config_dir, so that file is no reason to skip.
    if settings_file.exists():
        return
    # Import the pinned runtime's SettingsManager to create a complete versioned settings file.
    # Only the first managed launch writes these defaults; later user settings are left intact.
    from ultralytics.utils import SETTINGS

    # Ultralytics may already have been imported with a different config root.
    if SETTINGS.file.resolve() == settings_file.resolve():
        SETTINGS.update({"sync": False, "clearml": False})
