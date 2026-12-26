import json

import pytest

from smartrain.services.learn.progress import default_progress, load_progress, save_progress
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def test_progress_atomic_roundtrip(tmp_path) -> None:
    path = tmp_path / "progress.json"
    data = default_progress("engineer")
    data["tracks"]["engineer"]["completed"] = ["ult_01_dataset"]
    save_progress(path, data)
    loaded = load_progress(path)
    assert loaded["schema_version"] == 3
    assert loaded["track"] == "engineer"
    assert loaded["completed"] == ["ult_01_dataset"]
    assert loaded["tracks"]["operator"]["completed"] == []
    save_progress(path, loaded)
    assert path.with_suffix(".json.bak").is_file()


def test_v1_progress_migrates_by_verification_route(tmp_path) -> None:
    path = tmp_path / "progress.json"
    legacy = {
        "schema_version": 1,
        "track": "operator",
        "completed": ["unit_operator", "unit_engineer", "unit_unverified"],
        "viewed": ["unit_operator", "unit_engineer"],
        "mastered": ["unit_operator"],
        "practiced_skills": ["legacy_skill"],
        "mastered_skills": ["legacy_skill"],
        "hints_used": {"unit_operator": 2},
        "achievements": [],
        "verified_files": {
            "operator:unit_operator": {"task_id": "check_a"},
            "engineer:unit_engineer": {"task_id": "check_b"},
        },
        "projects": {"engineer:unit_engineer": {"path": "work/engineer/unit_engineer"}},
        "current_unit": "unit_operator",
        "activity_enabled": False,
        "last_device": "cpu",
        "updated_at": None,
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    migrated = load_progress(path)

    assert migrated["schema_version"] == 3
    assert migrated["tracks"]["operator"]["completed"] == ["unit_operator", "unit_unverified"]
    assert migrated["tracks"]["engineer"]["completed"] == ["unit_engineer"]
    assert migrated["tracks"]["operator"]["mastered"] == ["unit_operator"]
    assert migrated["tracks"]["engineer"]["mastered"] == []
    assert migrated["tracks"]["operator"]["hints_used"] == {"unit_operator": 2}
    assert migrated["verified_files"].keys() == legacy["verified_files"].keys()
    assert json.loads(path.with_suffix(".json.bak").read_text(encoding="utf-8"))["schema_version"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 3
    assert migrated["attempts"]["engineer:unit_engineer"][0]["path"] == "work/engineer/unit_engineer"


def test_workspace_progress_and_hints_are_route_specific(tmp_path) -> None:
    ws = LearningWorkspace(tmp_path / "learn")
    ws.create_project("ult_01_dataset", "operator")
    operator_hint = ws.reveal_hint("ult_01_dataset", "operator")
    assert operator_hint["hints_revealed"] == 1

    ws.create_project("ult_01_dataset", "engineer")
    engineer_view = ws.unit_view("ult_01_dataset", "engineer")
    assert engineer_view["hints_revealed"] == 0
    assert not engineer_view["completed"]

    data = ws.load_progress()
    data["tracks"]["engineer"]["completed"].append("ult_01_dataset")
    ws.save_progress(data)
    # An old route flag on its own cannot substitute for an attempt receipt.
    assert ws.unit_view("ult_01_dataset", "engineer")["needs_recheck"]
    assert not ws.unit_view("ult_01_dataset", "engineer")["completed"]
    assert ws.public_progress()["tracks"]["engineer"]["historical_completed"] == ["ult_01_dataset"]
    assert not ws.unit_view("ult_01_dataset", "operator")["completed"]
