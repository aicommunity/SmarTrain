"""Server-side support for the Learn UI: run log windowing, attempts list, skills map."""
from __future__ import annotations

import pytest

from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def test_progress_redraws_collapse_and_keep_useful_output() -> None:
    session = RunSession()
    chunks = ["TRAIN_IMGSZ=64\r\nlearn.device=cpu\r\n", "Downloading 10%\r", "Downloading 2",
              "0%\rDownloading 30%", "\rDownloading 100%\n", "TRAIN_OK\r\n"]
    for chunk in chunks:
        session._append(chunk)
    assert session._log == "TRAIN_IMGSZ=64\r\nlearn.device=cpu\r\nDownloading 100%\nTRAIN_OK\r\n"


def test_thousands_of_redraws_do_not_evict_early_markers() -> None:
    session = RunSession()
    session._append("MARKER=1\n")
    for percent in range(5000):
        session._append(f"\rDownloading {percent % 100}% ━━━━━━━━━━━━ 1.0/5.4MB")
    session._append("\nTRAIN_OK\n")
    status = session.status()
    assert status["log"].startswith("MARKER=1\n")
    assert "TRAIN_OK" in status["log"]
    assert status["log_truncated"] is False


def test_unit_view_lists_attempts_with_active_flag(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    assert workspace.unit_view("st_02_scan", "operator")["attempts"] == []
    original = workspace.read_code("st_02_scan", "operator")  # prepares the project, as /api/workspace does
    first = workspace.unit_view("st_02_scan", "operator")
    assert [item["active"] for item in first["attempts"]] == [True]
    workspace.new_attempt("st_02_scan", "operator", "setup_and_scan.py", original["content"] + "\n# draft\n")
    second = workspace.unit_view("st_02_scan", "operator")
    assert [item["active"] for item in second["attempts"]] == [False, True]
    assert all(item["id"] and item["created_at"] for item in second["attempts"])


def test_catalog_units_carry_skills_for_the_skills_map(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    units = workspace.list_units("operator")
    assert all(isinstance(unit["skills"], list) for unit in units)
    by_id = {unit["id"]: unit for unit in units}
    assert by_id["ml_01b_training"]["skills"] == ["nn_training"]
    names = workspace._catalog_data["skill_names"]
    assert all(skill in names for unit in units for skill in unit["skills"])
