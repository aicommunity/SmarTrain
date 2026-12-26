import pytest

from smartrain.services.learn.catalog import (
    MIN_PROSE_CHARS_BY_UNIT,
    clear_catalog_cache,
    load_catalog,
    load_checks,
    validate_catalog_integrity,
)
from smartrain.services.learn.lesson_markup import prose_length
from smartrain.services.learn.resources import course_resource

pytestmark = pytest.mark.learn


def test_catalog_loads_and_is_consistent() -> None:
    clear_catalog_cache()
    data, units = load_catalog()
    checks = load_checks()
    assert data["schema_version"] == 1
    expected = [
        "ml_01_neural_networks", "ml_01b_training", "ml_02_vision_tasks", "yolo_01_overview",
        "ult_01_dataset", "ult_02_train", "ult_03_val", "ult_04_predict", "ult_05_export",
        "st_01_workspace", "st_02_scan", "st_03_merge", "st_04_train_cli", "st_05_analyze",
        "st_06_test_registry", "lab_01_prep", "lab_02_knobs", "project_capstone",
        "real_01_audit", "real_02_train", "real_03_diagnose", "own_01_data", "own_02_compare", "own_03_defend",
    ]
    assert list(units) == expected
    assert all(isinstance(check.get("version"), int) and check["version"] >= 1
               for check in checks.values())
    unit_ids = list(units)
    assert unit_ids[:4] == ["ml_01_neural_networks", "ml_01b_training", "ml_02_vision_tasks", "yolo_01_overview"]
    assert unit_ids[4] == "ult_01_dataset"
    assert "ult_02_train" in units
    assert "project_capstone" in units
    problems = validate_catalog_integrity()
    assert problems == [], problems
    for unit in units.values():
        assert unit["task"] in checks
        if unit.get("transfer_task"):
            assert unit["transfer_task"] in checks


def test_deep_smartrain_lessons_meet_prose_and_self_check_targets() -> None:
    _, units = load_catalog()
    checks = load_checks()
    for unit_id in ("st_02_scan", "st_04_train_cli"):
        unit = units[unit_id]
        assert MIN_PROSE_CHARS_BY_UNIT[unit_id] == 6000
        assert prose_length(course_resource(unit["source"])) >= MIN_PROSE_CHARS_BY_UNIT[unit_id]
        self_check = checks[unit["self_check"]]
        assert len(self_check["questions"]) == 4
        assert all(len(question["options"]) == 4 for question in self_check["questions"])


def test_capstone_self_check_and_experiment_report_contract_are_catalogued() -> None:
    _, units = load_catalog()
    checks = load_checks()
    unit = units["project_capstone"]
    assert unit["self_check"] == "project_capstone_self"
    assert len(checks[unit["self_check"]]["questions"]) == 5
    assert all(len(question["options"]) == 4 for question in checks[unit["self_check"]]["questions"])
    assert checks[unit["task"]]["version"] == 7
    assert any(condition["kind"] == "capstone_experiment_contract"
               for condition in checks[unit["task"]]["conditions"])


def test_transfer_parameter_checks_use_saved_student_values() -> None:
    checks = load_checks()
    expected = {
        "ult_02_train_transfer": ("yaml_path_equals", "runs/detect/learn_train/args.yaml", "expected", 96),
        "ult_03_val_transfer": ("json_path_equals", "runs/detect/learn_val/validation_report.json", "expected", 96),
        "ult_04_predict_transfer": ("prediction_comparison", None, "expected_selected_conf", 0.01),
        "ult_05_export_transfer": ("onnx_parity_report", None, "imgsz", 96),
        "st_04_train_cli_transfer": ("training_run_image_size", None, "expected", 96),
    }
    for check_id, (kind, path, field, value) in expected.items():
        check = checks[check_id]
        assert "script_args" not in check, check_id
        contracts = [condition for condition in check.get("conditions", []) if condition.get("kind") == kind]
        assert len(contracts) == 1, check_id
        contract = contracts[0]
        if path is not None:
            assert contract.get("path") == path, check_id
        assert contract.get(field) == value, check_id


def test_every_packaged_starter_belongs_to_a_lesson() -> None:
    """Starter folders ship in the wheel; one no lesson uses is dead weight (E3)."""
    from pathlib import Path

    _data, units = load_catalog()
    used = {unit["starter"] for unit in units.values() if unit.get("starter")}
    starters = Path(__file__).resolve().parents[1] / "smartrain" / "courses" / "starters"
    present = {f"starters/{path.name}" for path in starters.iterdir()
               if path.is_dir() and path.name != "__pycache__"}
    assert present - used == set()
    assert used - present == set()
