"""Test CI lint counts and enforcement of zero-error budgets."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "check_lint_baseline.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_lint_baseline", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_ruff_counts() -> None:
    mod = _load_module()
    assert mod._extract_count("Found 283 errors.\n", tool="ruff") == 283
    assert mod._extract_count("Found 1 error.\n", tool="ruff") == 1
    assert mod._extract_count("All checks passed!\n", tool="ruff") == 0
    assert mod._extract_count("weird output", tool="ruff") is None


def test_extract_mypy_counts() -> None:
    mod = _load_module()
    assert mod._extract_count("Found 373 errors in 80 files (checked 372 source files)\n", tool="mypy") == 373
    assert mod._extract_count("Found 1 error in 1 file (checked 1 source file)\n", tool="mypy") == 1
    assert mod._extract_count("Success: no issues found in 12 source files\n", tool="mypy") == 0
    assert mod._extract_count("Found 2 errors in 1 file (checked 1 source file)\n", tool="mypy") == 2


@pytest.mark.parametrize(
    ("ruff", "mypy", "expected"),
    [
        ((0, "All checks passed!"), (0, "Success: no issues found in 1 source file"), 0),
        ((1, "Found 1 error."), (0, "Success: no issues found in 1 source file"), 1),
        ((0, "All checks passed!"), (1, "Found 1 error in 1 file (checked 1 source file)"), 1),
        ((0, "Found 1 error."), (0, "Success: no issues found in 1 source file"), 1),
        ((0, "All checks passed!"), (0, "Found 1 error in 1 file (checked 1 source file)"), 1),
        ((2, "All checks passed!"), (0, "Success: no issues found in 1 source file"), 1),
        ((0, "All checks passed!"), (2, "Success: no issues found in 1 source file"), 1),
    ],
)
def test_zero_error_budgets(monkeypatch, ruff, mypy, expected) -> None:
    mod = _load_module()
    calls = []

    def run(cmd):
        calls.append(cmd[2:])
        if "--select" in cmd:
            return 0, "All checks passed!"
        return ruff if cmd[2] == "ruff" else mypy

    monkeypatch.setattr(mod, "_run", run)
    assert mod.main() == expected
    assert calls == [
        ["ruff", "check", "smartrain", "tests", "installer", "scripts", "tools", "--select", "F821,E9"],
        ["ruff", "check", "smartrain", "tests", "installer", "scripts", "tools"],
        ["mypy", "smartrain"],
    ]


def test_cpu_ci_constraints_are_valid_exact_requirements():
    from pathlib import Path

    from packaging.requirements import Requirement

    source = Path(__file__).resolve().parents[1] / "scripts/ci/constraints.txt"
    requirements = [Requirement(line) for line in source.read_text().splitlines()
                    if line.strip() and not line.startswith("#")]
    assert requirements
    for requirement in requirements:
        assert len(list(requirement.specifier)) == 1
        assert next(iter(requirement.specifier)).operator == "=="
        assert "*" not in str(requirement.specifier)
