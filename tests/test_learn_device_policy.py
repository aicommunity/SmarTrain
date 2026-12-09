import os

import pytest

from smartrain.services.learn.device_policy import resolve_learn_device, should_skip_cuda_check
from smartrain.services.learn.execution_profile import configure_learn_execution

pytestmark = pytest.mark.learn


def test_resolve_explicit_cpu(monkeypatch) -> None:
    monkeypatch.delenv("SMART_TRAIN_LEARN_DEVICE", raising=False)
    assert resolve_learn_device("cpu") == "cpu"


def test_resolve_env(monkeypatch) -> None:
    monkeypatch.setenv("SMART_TRAIN_LEARN_DEVICE", "cpu")
    assert resolve_learn_device(None) == "cpu"


def test_skip_cuda_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr("smartrain.services.learn.device_policy.cuda_available", lambda: False)
    skip, reason = should_skip_cuda_check({"requires_cuda": True}, "0")
    assert skip is True
    assert "CUDA" in reason


def test_explicit_cuda_device_does_not_silently_fall_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr("smartrain.services.learn.device_policy.validate_device_available",
                        lambda _device: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")))
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        resolve_learn_device("0")


def test_learn_execution_uses_cuda_when_auto_detected(monkeypatch) -> None:
    original_device = os.environ.get("SMART_TRAIN_LEARN_DEVICE")
    original_profile = os.environ.get("SMART_TRAIN_LEARN_PROFILE")
    monkeypatch.delenv("SMART_TRAIN_LEARN_DEVICE", raising=False)
    monkeypatch.delenv("SMART_TRAIN_LEARN_PROFILE", raising=False)
    monkeypatch.setattr("smartrain.services.learn.execution_profile.default_device_value", lambda: "0")
    monkeypatch.setattr("smartrain.services.learn.execution_profile.validate_device_available", lambda _device: None)
    monkeypatch.setattr("smartrain.services.learn.execution_profile.resolve_device_request", lambda request: request)
    monkeypatch.setattr("smartrain.services.learn.execution_profile._cuda_available", lambda: True)

    try:
        selected = configure_learn_execution()
        assert selected["id"] == "cuda"
        assert selected["device"] == "0"
        assert selected["train_images"] == 240
        assert selected["epochs"] == 20
        assert os.environ["SMART_TRAIN_LEARN_PROFILE"] == "cuda"
    finally:
        if original_device is None:
            os.environ.pop("SMART_TRAIN_LEARN_DEVICE", None)
        else:
            os.environ["SMART_TRAIN_LEARN_DEVICE"] = original_device
        if original_profile is None:
            os.environ.pop("SMART_TRAIN_LEARN_PROFILE", None)
        else:
            os.environ["SMART_TRAIN_LEARN_PROFILE"] = original_profile


def test_explicit_cpu_keeps_cpu_profile_even_if_cuda_exists(monkeypatch) -> None:
    original_device = os.environ.get("SMART_TRAIN_LEARN_DEVICE")
    original_profile = os.environ.get("SMART_TRAIN_LEARN_PROFILE")
    monkeypatch.setenv("SMART_TRAIN_LEARN_DEVICE", "cpu")
    monkeypatch.delenv("SMART_TRAIN_LEARN_PROFILE", raising=False)
    monkeypatch.setattr("smartrain.services.learn.execution_profile._cuda_available", lambda: True)

    try:
        selected = configure_learn_execution()
        assert selected["id"] == "cpu"
        assert selected["device"] == "cpu"
        assert selected["train_images"] == 12
        assert selected["epochs"] == 1
    finally:
        if original_device is None:
            os.environ.pop("SMART_TRAIN_LEARN_DEVICE", None)
        else:
            os.environ["SMART_TRAIN_LEARN_DEVICE"] = original_device
        if original_profile is None:
            os.environ.pop("SMART_TRAIN_LEARN_PROFILE", None)
        else:
            os.environ["SMART_TRAIN_LEARN_PROFILE"] = original_profile


def test_explicit_cuda_profile_rejects_unavailable_device(monkeypatch) -> None:
    monkeypatch.setenv("SMART_TRAIN_LEARN_PROFILE", "cuda")
    monkeypatch.delenv("SMART_TRAIN_LEARN_DEVICE", raising=False)
    monkeypatch.setattr("smartrain.services.learn.execution_profile.default_device_value", lambda: "cpu")
    with pytest.raises(ValueError, match="не соответствует"):
        configure_learn_execution()
