import pytest

from smartrain.services.learn.catalog import clear_catalog_cache, load_catalog, load_checks, validate_catalog_integrity

pytestmark = pytest.mark.learn


def test_catalog_loads_and_is_consistent() -> None:
    clear_catalog_cache()
    data, units = load_catalog()
    checks = load_checks()
    assert data["schema_version"] == 1
    assert len(units) >= 14
    assert "ult_02_train" in units
    assert "project_capstone" in units
    problems = validate_catalog_integrity()
    assert problems == [], problems
    for unit in units.values():
        assert unit["task"] in checks
        if unit.get("transfer_task"):
            assert unit["transfer_task"] in checks
