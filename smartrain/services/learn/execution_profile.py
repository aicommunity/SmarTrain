"""Deterministic CPU/CUDA profiles shared by lesson datasets and scripts."""

from __future__ import annotations

import os
from typing import Any

from smartrain.core.runtime.device_selector import (
    default_device_value,
    is_cuda_device,
    resolve_device_request,
    validate_device_available,
)

PROFILE_ENV = "SMART_TRAIN_LEARN_PROFILE"
DEVICE_ENV = "SMART_TRAIN_LEARN_DEVICE"
PROFILE_VERSION = 2
TRAINING_UNITS = ("ult_02_train", "ult_03_val", "ult_04_predict", "ult_05_export",
                  "st_04_train_cli", "st_05_analyze", "st_06_test_registry", "lab_02_knobs", "project_capstone")

_PROFILES: dict[str, dict[str, Any]] = {
    "cpu": {
        "id": "cpu",
        "dataset_profile": "short",
        "train_images": 12,
        "val_images": 12,
        "test_images": 12,
        "epochs": 1,
    },
    "cpu_train": {
        "id": "cpu_train", "dataset_profile": "cpu_train", "train_images": 24, "val_images": 12,
        "test_images": 12, "epochs": 3, "batch": 4, "seed": 20261209, "start": "learn.pt",
        "profile_version": PROFILE_VERSION,
    },
    "cpu_experiment": {
        "id": "cpu_experiment", "dataset_profile": "cpu_experiment", "train_images": 120,
        "val_images": 12, "test_images": 64, "epochs": 10,
    },
    "cuda": {
        "id": "cuda",
        "dataset_profile": "extended",
        "train_images": 240,
        "val_images": 12,
        "test_images": 12,
        "epochs": 20,
        "batch": 8,
    },
}


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - discovery must remain safe for lightweight course tools
        return False


def resolve_execution_profile(
    *, device: str | None = None, profile: str | None = None, validate_device: bool = True
) -> str:
    """Resolve one explicit profile; a CUDA request never silently becomes CPU."""
    requested_profile = str(profile or os.environ.get(PROFILE_ENV) or "").strip().casefold()
    aliases = {"short": "cpu", "extended": "cuda"}
    requested_profile = aliases.get(requested_profile, requested_profile)
    requested_device = str(device or os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "").strip()
    if requested_profile:
        if requested_profile not in _PROFILES:
            raise ValueError(f"Неизвестный профиль Learn: {requested_profile!r}; используйте cpu или cuda")
        if validate_device and requested_device and requested_device.casefold() != "auto":
            device_profile = "cuda" if is_cuda_device(requested_device) else "cpu"
            if device_profile != ("cpu" if requested_profile in {"cpu_train", "cpu_experiment"} else requested_profile):
                raise ValueError(
                    f"Профиль Learn {requested_profile!r} не соответствует устройству {requested_device!r}"
                )
        if validate_device and requested_profile == "cuda" and not _cuda_available():
            raise RuntimeError("Профиль Learn CUDA запрошен, но CUDA недоступна в этом Python-окружении")
        return requested_profile

    if not requested_device:
        requested_device = default_device_value()
    if is_cuda_device(requested_device):
        if not _cuda_available():
            raise RuntimeError(f"Устройство {requested_device!r} запрошено, но CUDA недоступна")
        return "cuda"
    return "cpu"


def profile_id_for_device(device: str | None, unit_id: str = "") -> str:
    """Return the profile implied by a device already selected for this job."""
    if is_cuda_device(device):
        return "cuda"
    return "cpu_train" if any(unit_id == u or unit_id.startswith(u + "_") for u in TRAINING_UNITS) else "cpu"


def execution_profile(
    *, device: str | None = None, profile: str | None = None, validate_device: bool = True
) -> dict[str, Any]:
    """Return a fresh profile mapping so callers cannot mutate the shared definition."""
    import copy

    return copy.deepcopy(
        _PROFILES[resolve_execution_profile(device=device, profile=profile, validate_device=validate_device)]
    )


def configure_cpu_threads(default: int | None = None) -> None:
    """Keep local CPU labs usable on shared machines, including YOLO's select_device reset."""
    setting = os.environ.get("SMART_TRAIN_LEARN_CPU_THREADS")
    if not setting and default is None:
        return
    import torch
    from ultralytics.utils import torch_utils

    n = int(setting) if setting else int(default or 0)
    if not 1 <= n <= max(os.cpu_count() or 1, 1):
        raise ValueError("SMART_TRAIN_LEARN_CPU_THREADS должен быть от 1 до числа доступных процессоров.")
    torch_utils.NUM_THREADS = n
    torch.set_num_threads(n)


def configure_learn_execution(*, training: bool = False) -> dict[str, Any]:
    """Resolve and export the same device/profile pair to a lesson and its children."""
    requested_device = str(os.environ.get(DEVICE_ENV) or "").strip()
    requested_profile = str(os.environ.get(PROFILE_ENV) or "").strip().casefold()
    aliases = {"short": "cpu", "extended": "cuda"}
    requested_profile = aliases.get(requested_profile, requested_profile)

    if not requested_device or requested_device.casefold() == "auto":
        if requested_profile in {"cpu", "cpu_train", "cpu_experiment"}:
            requested_device = "cpu"
        else:
            requested_device = default_device_value()

    if is_cuda_device(requested_device):
        validate_device_available(requested_device)
    device = resolve_device_request(requested_device)
    if training and device == "cpu":
        configure_cpu_threads()
    if training and not is_cuda_device(device) and requested_profile in {"", "cpu"}:
        requested_profile = "cpu_train"
    profile = execution_profile(device=device, profile=requested_profile)
    os.environ[DEVICE_ENV] = device
    os.environ[PROFILE_ENV] = str(profile["id"])
    return {**profile, "device": device, "profile_version": PROFILE_VERSION}


def starting_weights(execution: dict[str, Any]) -> str:
    """Only CPU training lessons start from a separate train-only checkpoint."""
    import hashlib
    from importlib import resources
    from pathlib import Path

    from smartrain.core.training.managed_model_resolver import resolve_managed_model

    if execution["id"] != "cpu_train":
        return resolve_managed_model("yolo11n.pt") or "yolo11n.pt"
    base = Path(str(resources.files("smartrain"))) / "courses/assets/learn_reference/start"
    path = base / "learn.pt"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != "1878370bbf94602a68bf09cf504234a3c2d338b1a52445e832944357b3500834":
        raise RuntimeError("Учебные стартовые веса отсутствуют или повреждены. Переустановите SmarTrain.")
    print("Старт CPU — YOLO11n, 120 других кадров train, 10 эпох. Дообучение на 24 кадрах.", flush=True)
    return str(path)
