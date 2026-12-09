"""Run the Learn UI JavaScript tests from pytest too (E8); skipped where Node is not installed."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.learn

JS_TESTS = Path(__file__).parent / "js"


def test_learn_ui_javascript_tests_pass() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    files = sorted(str(path) for path in JS_TESTS.glob("*.test.mjs"))
    assert files, "no JavaScript tests found"
    result = subprocess.run([node, "--test", *files], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=300)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
