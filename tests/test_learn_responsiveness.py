"""Opening a lesson and starting the first job must not wait for slow, avoidable work (U36)."""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.learn


def test_first_open_of_the_dataset_lesson_does_not_import_torch(tmp_path) -> None:
    # A fresh interpreter: torch may already be imported in the test process.
    script = textwrap.dedent(
        """
        import sys, time
        from smartrain.services.learn.workspace import LearningWorkspace

        workspace = LearningWorkspace(sys.argv[1])
        started = time.perf_counter()
        workspace.create_project("ult_01_dataset", "operator")
        print("torch" in sys.modules, round(time.perf_counter() - started, 2))
        """
    )
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "learn")],
                            capture_output=True, text=True, timeout=120, check=True)
    imported, _seconds = result.stdout.split()
    assert imported == "False", result.stdout


def test_ui_start_warms_the_device_probe_in_the_background(monkeypatch) -> None:
    from smartrain.services.learn import device_policy, http_service

    calls = []
    monkeypatch.setattr(device_policy, "resolve_learn_device", lambda request=None: calls.append(request) or "cpu")
    thread = http_service.warm_device_probe()
    thread.join(timeout=5)
    assert calls == [None]
    assert thread.daemon


def test_a_failing_device_probe_does_not_break_the_ui(monkeypatch) -> None:
    from smartrain.services.learn import device_policy, http_service

    def broken(request=None):
        raise RuntimeError("no device")

    monkeypatch.setattr(device_policy, "resolve_learn_device", broken)
    thread = http_service.warm_device_probe()
    thread.join(timeout=5)
    assert not thread.is_alive()
