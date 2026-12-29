import json
import time
from pathlib import Path

import pytest

from smartrain.services.learn.credits import digest
from smartrain.services.learn.workspace import LearningError, LearningWorkspace
from tools.learn import upgrade_profiles as profiles

pytestmark = pytest.mark.learn
UNIT = "st_02_scan"
KEY = f"operator:{UNIT}"


@pytest.mark.parametrize("missing_source", [False, True])
def test_current_edition_preserves_credits_draft_and_replay_on_a_copy(tmp_path, missing_source):
    root = tmp_path / "learn"
    original = tmp_path / "before"
    workspace = LearningWorkspace(root)
    profiles.seed_attempts(workspace)
    before = profiles.evidence(workspace)
    assert before["credits"]["operator"]["mastered"] == [profiles.UNIT]
    assert before["credits"]["engineer"] == dict(completed=[profiles.UNIT], mastered=[])
    records = before["records"]
    assert len(records["attempts"][profiles.KEY]) == 2
    active = records["active_attempts"][profiles.KEY]
    earned = records["requirements"][active]
    assert earned["transfer"]["job_id"] != earned["practice"]["job_id"]
    assert records["self_checks"]["operator:lab_02_knobs"]["correct"] == 5
    assert before["draft"]["content"] == profiles.DRAFT
    if missing_source:
        job = earned["practice"]["job_id"]
        (workspace.state_dir / "results" / job[:8] / "p/README.md").rename(tmp_path / "omitted.md")
    root.rename(original)
    archived = profiles.snapshot(original)
    profiles.clone(original, root)
    for _ in range(2):
        w = LearningWorkspace(root)
        assert profiles.evidence(w) == before
        assert not list(w.state_dir.glob("progress-before-edition-*.json"))
    profiles.check_files(original, root, tmp_path / "checks")
    result = profiles.check_replay(w)
    assert bool(result["preview"]["options"]["solution"]) == missing_source
    assert profiles.evidence(w) == before
    assert set(profiles.check_templates(w)) == set(profiles.TEMPLATES)
    root.rename(tmp_path / "new-work")
    profiles.clone(original, root)
    assert profiles.snapshot(original) == profiles.snapshot(root) == archived
    assert profiles.evidence(LearningWorkspace(root)) == before


def test_upgrade_guard_rejects_lost_files_or_modified_receipts(tmp_path):
    root = tmp_path / "learn"
    w = LearningWorkspace(root)
    profiles.seed_attempts(w)
    archive = tmp_path / "backup"
    profiles.clone(root, archive)
    with pytest.raises(ValueError):
        profiles.clone(root, archive)
    source = w.project_dir(profiles.UNIT) / "README.md"
    source.rename(tmp_path / "saved")
    with pytest.raises(AssertionError, match="README.md"):
        profiles.check_files(archive, root, tmp_path / "lost")
    (tmp_path / "saved").rename(source)
    data = w.load_progress()
    data["verified_files"][profiles.KEY]["result_id"] = "0" * 32
    w.save_progress(data)
    with pytest.raises(AssertionError, match="verified_files"):
        profiles.check_files(archive, root, tmp_path / "modified")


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
    source = w.project_dir(UNIT) / "setup_and_scan.py"
    source.write_bytes(source.read_bytes() + b"\n# Changed after preview\n")
    with pytest.raises(LearningError):
        w.upgrade(*args, expected=plan["plan"], preview=False)
    plan = w.upgrade(*args)
    (old / "datasets/datasets_info.json").write_text("{}")
    with pytest.raises(LearningError):
        w.upgrade(*args, expected=plan["plan"], preview=False)
    assert not w.upgrade(*args)["earned"]
    data = w.load_progress()
    data["reset_at"] = time.time()
    w.save_progress(data)
    assert not w.upgrade(*args)["earned"]


def test_programme_interrupted_before_commit_can_be_reopened(tmp_path, monkeypatch):
    from smartrain.services.learn import programme
    w = LearningWorkspace(tmp_path)
    w.create_project("st_01_workspace")
    data = w.load_progress()
    for key in ("programme_revision", "programme_history", "requirements_schema", "requirements"):
        data.pop(key, None)
    data["tracks"]["operator"]["mastered"] = ["st_01_workspace"]
    original = json.dumps(data).encode("utf-8")
    w.progress_path.write_bytes(original)
    def interrupt(*args):
        raise OSError("test interruption")

    with monkeypatch.context() as m:
        m.setattr(programme, "upgrade_programme", interrupt)
        with pytest.raises(OSError, match="test interruption"):
            LearningWorkspace(tmp_path)
    assert w.progress_path.read_bytes() == original
    assert next(w.state_dir.glob("progress-before-edition-*.json")).read_bytes() == original
    recovered = LearningWorkspace(tmp_path)
    status = recovered.status()
    assert not status["previous_programme"]["complete"]
    assert "st_01_workspace" in status["previous_programme"]["unconfirmed"]
    assert status["mastered"] == 0 and status["historical_mastered"] == 1
    assert LearningWorkspace(tmp_path).status() == status


@pytest.mark.parametrize("damaged", [False, True])
def test_missing_first_practice_from_014_cli_is_restored_only_from_matching_receipts(tmp_path, monkeypatch, damaged):
    w = LearningWorkspace(tmp_path)
    w.create_project(UNIT)

    def grade(task, folder, **kwargs):
        project = kwargs["workdir"] / "p"
        project.mkdir(parents=True)
        return dict(ok=True, status=0, skipped=False, exit_code=0, task_id=task,
                    check_version=w.checks[task]["version"], workdir=str(project))

    monkeypatch.setattr("smartrain.services.learn.workspace.check_task", grade)
    result = w.run_check(unit_id=UNIT)
    w.run_check(unit_id=UNIT)
    data = w.load_progress()
    data.pop("programme_revision")
    evidence = data["requirements"][data["active_attempts"][KEY]]
    evidence.pop("practice")
    w.save_progress(data)
    if damaged:
        report = Path(result["result_path"]) / "learn-result.json"
        broken = json.loads(report.read_text(encoding="utf-8"))
        broken["attempt_id"] = "other"
        report.write_text(json.dumps(broken), encoding="utf-8")
    upgraded = LearningWorkspace(tmp_path)
    view = upgraded.unit_view(UNIT)
    assert view["mastered"] is not damaged
    assert view["requirements"]["missing"] == (["practice"] if damaged else [])
    assert view["requirements"]["earned"]["code"] == evidence["code"]
