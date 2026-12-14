from smartrain.services.learn.catalog import load_catalog
from smartrain.services.learn.workspace import LearningWorkspace


def test_every_transfer_has_visible_edit_targets_in_its_actual_file(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    _, units = load_catalog()
    for unit_id, unit in units.items():
        if not unit.get("transfer_task"):
            continue
        project = unit["project"]
        relative = project.get("default_by_phase", {}).get("transfer", project["default_file"])
        code = workspace.read_code(unit_id, "operator", relative)
        assert code["edit_targets"], f"{unit_id}: no targets in {relative}"
        if unit_id == "lab_02_knobs":
            target = next(item for item in code["edit_targets"] if item["id"] == "second_size")
            assert code["content"].splitlines()[target["line"] - 1].startswith("SIZE_B")


def test_metric_formatter_rejects_missing_and_nonfinite_values():
    import pytest

    from smartrain.services.learn.exercise_support import finite_number

    for value in (None, float("nan"), float("inf")):
        with pytest.raises((TypeError, RuntimeError)):
            finite_number(value, "mAP50")
    assert finite_number(0.0, "mAP50") == 0.0
