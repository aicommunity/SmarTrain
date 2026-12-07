import pytest

from smartrain.services.learn.device_policy import resolve_learn_device, should_skip_cuda_check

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
