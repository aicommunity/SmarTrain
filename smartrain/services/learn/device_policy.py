"""Resolve CPU/GPU device for learn checks and starters."""

from __future__ import annotations

import os
from typing import Any

from smartrain.core.runtime.device_selector import (
    default_device_value,
    is_cuda_device,
    resolve_device_request,
    validate_device_available,
)
from smartrain.services.learn import LEARN_DEVICE_ENV, LEARN_GPU_TESTS_ENV


def resolve_learn_device(
    request: str | None = None,
    *,
    check: dict[str, Any] | None = None,
) -> str:
    """Priority: explicit request > check.device (if not auto) > env > product default."""
    selected = None
    if request is not None and str(request).strip() and str(request).strip().lower() != "auto":
        selected = str(request).strip()
    if check is not None:
        check_device = str(check.get("device") or "auto").strip().lower()
        if selected is None and check_device and check_device != "auto":
            selected = check_device
    if selected is None:
        env = (os.environ.get(LEARN_DEVICE_ENV) or "").strip()
        if env and env.lower() != "auto":
            selected = env
    if selected is None:
        return resolve_device_request(None)
    # Explicit CUDA selection is a contract. The general resolver is designed
    # for recommendations and may choose the default device when a GPU is absent.
    if is_cuda_device(selected):
        validate_device_available(selected)
    return resolve_device_request(selected)


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def should_skip_cuda_check(check: dict[str, Any], device: str) -> tuple[bool, str]:
    """Return (skip, reason) when a CUDA-required check cannot run."""
    requires = bool(check.get("requires_cuda"))
    if not requires:
        return False, ""
    if is_cuda_device(device) and cuda_available():
        return False, ""
    if not cuda_available():
        return True, "CUDA unavailable; check requires_cuda=true"
    if not is_cuda_device(device):
        return True, f"device={device!r} is not CUDA but check requires_cuda=true"
    return False, ""


def gpu_tests_enabled() -> bool:
    return (os.environ.get(LEARN_GPU_TESTS_ENV) or "").strip().lower() in {"1", "true", "yes", "on"}


def doctor_device_report() -> dict[str, Any]:
    cuda = False
    cuda_count = 0
    torch_version = None
    try:
        import torch

        torch_version = str(getattr(torch, "__version__", None))
        cuda = bool(torch.cuda.is_available())
        if cuda:
            cuda_count = int(torch.cuda.device_count())
    except Exception as exc:  # noqa: BLE001
        return {
            "torch_version": torch_version,
            "cuda_available": False,
            "cuda_count": 0,
            "default_device": "cpu",
            "env_device": (os.environ.get(LEARN_DEVICE_ENV) or "").strip() or None,
            "error": str(exc),
        }
    return {
        "torch_version": torch_version,
        "cuda_available": cuda,
        "cuda_count": cuda_count,
        "default_device": default_device_value(),
        "env_device": (os.environ.get(LEARN_DEVICE_ENV) or "").strip() or None,
    }
