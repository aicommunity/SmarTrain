"""A transfer task must ask for something new: the practice solution alone may not pass it.

The fast tests compare check definitions. The slow test reproduces what a learner does: solve the
practice, press "check" again without editing anything, and expect the transfer check to refuse.
"""
from __future__ import annotations

import importlib.util
import shutil
import tempfile
from pathlib import Path

import pytest

from smartrain.core.training.managed_model_resolver import prefetch_learn_model, verified_cached_model
from smartrain.services.learn import LEARN_ROOT_ENV
from smartrain.services.learn.catalog import load_catalog, load_checks
from smartrain.services.learn.result_layout import path_budget
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn

_, UNITS = load_catalog()
CHECKS = load_checks()
TRANSFER_UNITS = sorted(unit_id for unit_id, unit in UNITS.items() if unit.get("transfer_task"))

# Edits a learner makes to pass the practice. Units not listed pass the practice as shipped.
PRACTICE_SOLUTIONS: dict[str, dict[str, tuple[str, str]]] = {
    "ult_01_dataset": {
        "dataset/data.yaml": ("path: REPLACE_ME", "path: ."),
        "dataset/data.yaml#val": ("val: broken/images", "val: val/images"),
    },
}


def _without_identity(check: dict) -> dict:
    return {key: value for key, value in check.items() if key not in {"id", "version", "success"}}


def test_original_practical_units_have_a_transfer_and_applied_units_have_one_check() -> None:
    practical = {unit_id for unit_id, unit in UNITS.items()
                 if unit.get("project", {}).get("interaction") == "code" and unit_id != "project_capstone"}
    applied = {"real_01_audit", "real_02_train", "real_03_diagnose",
               "own_01_data", "own_02_compare", "own_03_defend"}
    assert practical == set(TRANSFER_UNITS) | applied
    assert applied.isdisjoint(TRANSFER_UNITS)
    assert all(CHECKS[UNITS[uid]["task"]]["kind"] == "applied" for uid in applied)


@pytest.mark.parametrize("unit_id", TRANSFER_UNITS)
def test_transfer_check_is_not_a_copy_of_the_practice_check(unit_id: str) -> None:
    unit = UNITS[unit_id]
    practice, transfer = CHECKS[unit["task"]], CHECKS[unit["transfer_task"]]
    assert unit["transfer_task"] != unit["task"]
    assert _without_identity(transfer) != _without_identity(practice)
    assert "script_args" not in transfer, "the transfer must not pass the new parameter for the learner"


def _apply_practice_solution(workspace: LearningWorkspace, unit_id: str) -> None:
    if workspace.get_unit(unit_id).get("programming"):
        import runpy
        group = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))
        code = workspace.read_code(unit_id, "operator", "solution.py")
        workspace.save_code(unit_id, group["SOLUTIONS"][unit_id], code["sha256"], "operator", "solution.py")
    for key, (old, new) in PRACTICE_SOLUTIONS.get(unit_id, {}).items():
        rel = key.split("#", 1)[0]
        code = workspace.read_code(unit_id, "operator", rel)
        assert old in code["content"], f"{unit_id}: starter changed, update PRACTICE_SOLUTIONS"
        workspace.save_code(unit_id, code["content"].replace(old, new), code["sha256"], "operator", rel)


@pytest.fixture(scope="session")
def shared_model_cache(tmp_path_factory) -> Path:
    """One verified yolo11n.pt for the whole session: an existing Learn cache or a single download."""
    found = verified_cached_model("yolo11n.pt")
    if found is None:
        try:
            found = prefetch_learn_model("yolo11n.pt", tmp_path_factory.mktemp("model-cache"))
        except Exception as exc:  # noqa: BLE001 - offline machines cannot run the slow matrix
            pytest.skip(f"yolo11n.pt is not cached and cannot be downloaded: {exc}")
    return found


@pytest.fixture
def budget_learn_root():
    """A Learn root exactly as long as result_layout allows on Windows without long paths.

    pytest's own tmp_path is longer than that, so the root is padded up from a short temp folder:
    the matrix then proves that the deepest SmarTrain files still fit at the advertised limit."""
    base = Path(tempfile.mkdtemp(prefix="s"))
    limit = path_budget(base, UNITS, long_paths=False)["max_root_length"]
    padding = max(1, limit - len(str(base)) - 1)
    yield base / ("L" * padding)
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.learn_slow
@pytest.mark.parametrize("unit_id", TRANSFER_UNITS)
def test_transfer_refuses_the_untouched_practice_solution(unit_id: str, budget_learn_root: Path, monkeypatch,
                                                          shared_model_cache: Path) -> None:
    if unit_id == "ult_05_export" and not all(importlib.util.find_spec(name) for name in ("onnx", "onnxruntime")):
        pytest.skip('ONNX export needs the optional group: pip install -e ".[learn-export]"')
    root = budget_learn_root
    models = root / ".smartrain-learn" / "assets" / "models"
    models.mkdir(parents=True)
    shutil.copy2(shared_model_cache, models / "yolo11n.pt")
    monkeypatch.setenv(LEARN_ROOT_ENV, str(root))
    monkeypatch.setenv("SMART_TRAIN_LEARN_DEVICE", "cpu")

    workspace = LearningWorkspace(root)
    workspace.read_code(unit_id, "operator")
    _apply_practice_solution(workspace, unit_id)
    if unit_id == "st_05_analyze":
        import time

        from smartrain.services.learn.jobs import JobManager
        from smartrain.services.learn.run_session import RunSession

        jobs = JobManager(workspace, RunSession())
        job = jobs.start("run", unit_id, "operator", device="cpu")
        while job["state"] in {"queued", "running"}:
            time.sleep(0.25)
            job = jobs.get(job["job_id"])
        assert job["state"] == "passed", job["log"][-1500:]

    practice = workspace.run_check(UNITS[unit_id]["task"], device="cpu", track="operator", unit_id=unit_id)
    assert practice["ok"], f"{unit_id}: practice solution failed: {practice.get('detail')}"
    assert workspace.unit_view(unit_id, "operator")["phase"] == "transfer"

    transfer = workspace.run_check(UNITS[unit_id]["transfer_task"], device="cpu", track="operator",
                                   unit_id=unit_id)
    assert not transfer["ok"], f"{unit_id}: transfer passed without any new edit: {transfer.get('detail')}"
    assert workspace.unit_view(unit_id, "operator")["mastered"] is False
