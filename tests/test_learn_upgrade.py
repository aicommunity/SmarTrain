import json
import time
from pathlib import Path

import pytest

from smartrain.services.learn.credits import digest
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn
UNIT = "st_02_scan"
KEY = f"operator:{UNIT}"


def old_attempt(w):
    folder = w.create_project(UNIT)
    data = w.load_progress()
    attempt = data["attempts"][KEY][0]
    attempt.pop("unit_version")
    data["tracks"]["operator"]["mastered"].append(UNIT)
    w.save_progress(data)
    return attempt["id"], folder


def old_check(w, attempt, phase):
    job_id = ("a" if phase == "practice" else "b") * 32
    folder = w.state_dir / "results" / job_id[:8]
    root = folder / "p"
    name = "learn_demo" if phase == "practice" else "learn_transfer"
    record = dict(classes={"helmet": 0, "vest": 1}, elements_count=36,
                  data_path="datasets/" + name, source_ref="raw_data/" + name)
    artifacts = []
    for rel, value in [("datasets/datasets_info.json", {name: record}), ("datasets/datasets_scan_summary.json", {}),
                       (f"datasets/{name}/dataset_passport.json", {}), (f"raw_data/{name}/dataset_manifest.json", {})]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
        artifacts.append(dict(path=rel, sha256=digest(p)))
    fields = dict(unit_id=UNIT, attempt_id=attempt, track="operator", phase=phase, task_id=UNIT+"_"+phase,
                  job_id=job_id, check_version=2)
    state = dict(status=0, ok=True, stale=False, skipped=False, exit_code=0)
    (folder / "job.json").write_text(json.dumps(dict(**fields, **state, unit_version=5, input_fingerprint="x")))
    (root / "learn-result.json").write_text(json.dumps(dict(**fields, observations=state, exercise_version=5,
            inputs={"source_fingerprint": "x"}, artifacts=artifacts)))
    return root


def test_transfer_of_receipts_and_recheck(tmp_path):
    import runpy
    w = LearningWorkspace(tmp_path)
    attempt, folder = old_attempt(w)
    public = w.public_progress()
    assert UNIT in public["historical_mastered"] and UNIT not in public["mastered"]
    assert UNIT in w.load_progress()["tracks"]["operator"]["mastered"]
    source = folder / "setup_and_scan.py"
    before = digest(source)
    old_check(w, attempt, "practice")
    transfer = old_check(w, attempt, "transfer")
    plan = w.upgrade(UNIT, "operator", attempt)
    assert len(plan["earned"]) == 2
    new = w.upgrade(UNIT, "operator", attempt, preview=False, expected=plan["plan"])
    assert new["unit"]["requirements"]["missing"] == ["code"]
    assert not new["unit"]["mastered"]
    assert not w.run_check(unit_id=UNIT)["ok"]
    solutions = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"]
    (Path(new["path"]) / "solution.py").write_text(solutions[UNIT], encoding="utf-8")
    result = w.run_check(unit_id=UNIT)
    assert result["ok"], result
    assert LearningWorkspace(tmp_path).unit_view(UNIT)["mastered"]
    assert UNIT in w.public_progress()["mastered"]
    assert digest(source) == before and transfer.exists()
    with pytest.raises(LearningError):
        w.upgrade(UNIT, "operator", attempt)


def test_partial_and_changed_plan(tmp_path):
    w = LearningWorkspace(tmp_path)
    attempt, _ = old_attempt(w)
    old = old_check(w, attempt, "practice")
    args = (UNIT, "operator", attempt)
    plan = w.upgrade(*args)
    assert list(plan["missing"]) == ["transfer"]
    (old / "datasets/datasets_info.json").write_text("{}")
    with pytest.raises(LearningError):
        w.upgrade(*args, expected=plan["plan"], preview=False)
    assert not w.upgrade(*args)["earned"]
    data = w.load_progress()
    data["reset_at"] = time.time()
    w.save_progress(data)
    assert not w.upgrade(*args)["earned"]
