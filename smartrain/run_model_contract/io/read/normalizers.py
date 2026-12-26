from __future__ import annotations

import os
from pathlib import Path

from smartrain.core.runtime.path_portable import is_abs_like, to_posix
from smartrain.run_model_contract.domain.types import BackendType, ModelFormat, TaskType


def normalize_path(path: str, *, anchor: str | Path | None = None) -> str:
    """
    Resolve a stored path to an absolute filesystem path.

    Relative paths are joined with ``anchor`` when provided (run/workspace root).
    Legacy absolute paths are resolved as-is.
    """
    raw = to_posix(str(path or "").strip())
    if not raw:
        raise ValueError("Empty path.")
    # Drive-letter / OS-native absolute
    if os.path.isabs(raw) or (len(raw) >= 3 and raw[1] == ":" and raw[2] in "/\\"):
        return str(Path(raw).expanduser().resolve())
    # POSIX absolute that exists on this machine
    if raw.startswith("/") and Path(raw).exists():
        return str(Path(raw).resolve())
    if anchor is not None and not is_abs_like(raw):
        joined = Path(anchor).expanduser().resolve().joinpath(*raw.split("/"))
        return str(joined.resolve())
    if anchor is not None and raw.startswith("/"):
        # Foreign POSIX abs: try as relative suffix under anchor is out of scope;
        # fall through to Path resolve (cwd-relative on Windows).
        pass
    return str(Path(raw).expanduser().resolve())


def normalize_task(task: str | None) -> TaskType:
    value = str(task or "").strip().lower()
    if value in {"detect", "detection", ""}:
        return "detection"
    if value in {"classify", "classification"}:
        return "classification"
    if value in {"segment", "segmentation"}:
        return "segmentation"
    return "detection"


def infer_task_from_model_name(model_name: str) -> TaskType | None:
    name = str(model_name or "").strip().lower()
    if "-cls" in name or "class" in name:
        return "classification"
    if "-seg" in name or "segment" in name:
        return "segmentation"
    return None


def model_format_from_path(path: Path) -> ModelFormat:
    match path.suffix.lower():
        case ".pt":
            return "pt"
        case ".onnx":
            return "onnx"
        case ".engine":
            return "engine"
        case ".trt":
            return "trt"
        case _:
            raise ValueError(f"Unsupported model format: {path.suffix!r}")


def infer_backend_from_format(model_format: ModelFormat) -> BackendType:
    if model_format == "onnx":
        return "onnxruntime"
    if model_format in {"engine", "trt"}:
        return "tensorrt"
    return "ultralytics"


def normalize_backend(backend: str | None) -> BackendType:
    value = str(backend or "").strip().lower()
    if not value or value == "ultralytics":
        return "ultralytics"
    if value == "onnxruntime":
        return "onnxruntime"
    if value == "tensorrt":
        return "tensorrt"
    return "external"


def provider_provenance(backend: BackendType, *identifiers: object) -> dict[str, str]:
    """Keep the original provider ID separate from the generic external backend."""
    if backend == "external":
        for value in identifiers:
            if isinstance(value, str) and value.strip().lower() not in {"", "external"}:
                return {"provider_id": value.strip()}
    return {}
