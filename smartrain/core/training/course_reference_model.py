"""Access the locally packaged Learn course reference checkpoint."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any


@lru_cache(maxsize=1)
def reference_model_manifest() -> dict[str, Any]:
    root = Path(resources.files("smartrain")).joinpath("courses", "assets", "learn_reference")
    manifest_path = root / "reference-manifest.json"
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FileNotFoundError("Пакет курса не содержит манифест эталонной модели") from exc
    if not isinstance(value, dict) or value.get("accepted") is not True:
        raise ValueError("Манифест эталонной модели не подтверждает успешную независимую оценку")
    return value


def reference_model_path() -> Path:
    """Return the packaged model only when its checksum matches the accepted manifest."""
    root = Path(resources.files("smartrain")).joinpath("courses", "assets", "learn_reference")
    manifest = reference_model_manifest()
    checkpoint = manifest.get("checkpoint") or {}
    relative = str(checkpoint.get("path") or "")
    relative_path = Path(relative)
    if relative_path.is_absolute() or any(part in {"", ".", ".."} for part in relative.replace("\\", "/").split("/")):
        raise ValueError("Путь эталонной модели в манифесте недопустим")
    path = root.joinpath(*relative.replace("\\", "/").split("/"))
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root.resolve())
    except (OSError, ValueError) as exc:
        raise FileNotFoundError("Не найден упакованный checkpoint эталонной модели") from exc
    if not resolved.is_file():
        raise FileNotFoundError("Не найден упакованный checkpoint эталонной модели")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != checkpoint.get("sha256"):
        raise ValueError("SHA-256 эталонной модели не совпадает с манифестом курса")
    return resolved
