"""Modules that switch stdout to UTF-8 on import must not make undecodable output fatal."""
from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", [
    "smartrain.services.datasets.datasets_json_former",
    "smartrain.services.datasets.dataset_roi_yolo",
])
def test_import_keeps_stdout_tolerant(module: str) -> None:
    # A strict stream broke every later test once a child process printed Russian text in cp1251.
    code = f"import sys, {module}; print(sys.stdout.encoding, sys.stdout.errors)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-2:] == ["utf-8", "replace"]
