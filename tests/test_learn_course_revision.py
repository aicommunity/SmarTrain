"""Regressions for attempts, assessment, CLI and the published 18-unit programme."""
from __future__ import annotations

import json
import runpy
import threading
from pathlib import Path

import pytest

from smartrain.services.learn import activity
from smartrain.services.learn.course_contracts import _validate_readme
from smartrain.services.learn.workspace import LearningError, LearningWorkspace
from smartrain.workflows.learn import learn_cli

pytestmark = pytest.mark.learn
DATASET = "ult_01_dataset"
LABEL = "dataset/test/labels/test_8.txt"
VEST = "1 0.7422 0.6133 0.1719 0.1953\n"
PAIRS = (DATASET, "ult_05_export", "st_01_workspace", "st_03_merge", "st_04_train_cli", "st_06_test_registry")


def test_cli_arguments_select_folder_before_and_after_subcommand(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SMART_TRAIN_LEARN_ROOT", str(tmp_path / "default"))
    for i, folder in enumerate((tmp_path / "A", tmp_path / "B")):
        args = ["--json", "--root", str(folder)]
        action = ["start", DATASET]
        learn_cli.main((args + action) if not i else (action + args))
        project = Path(json.loads(capsys.readouterr().out)["project"])
        assert folder in project.parents
        assert project.is_dir()
        LearningWorkspace(folder).save_learner_profile({"name": folder.name})
    assert not (tmp_path / "default").exists()
    assert LearningWorkspace(tmp_path / "A").learner_profile()["name"] == "A"
    assert LearningWorkspace(tmp_path / "B").learner_profile()["name"] == "B"


def fix_paths(project, validation="val/images"):
    yaml = project / "dataset/data.yaml"
    yaml.write_text(yaml.read_text(encoding="utf-8").replace("REPLACE_ME", ".")
                    .replace("broken/images", validation), encoding="utf-8")


def test_dataset_split_and_frame_are_checked(tmp_path):
    w = LearningWorkspace(tmp_path)
    project = w.create_project(DATASET)
    fix_paths(project, "./train/../train/images")
    assert not w.run_check(unit_id=DATASET, device="cpu")["ok"]
    yaml = project / "dataset/data.yaml"
    yaml.write_text(yaml.read_text(encoding="utf-8").replace("./train/../train/images", "./val/images"),
                    encoding="utf-8")
    assert w.run_check(unit_id=DATASET, device="cpu")["ok"]
    label = project / LABEL
    helmets = label.read_text()
    for bad in [VEST, helmets + VEST * 2, helmets + VEST.replace("0.7422", "0.9")]:
        label.write_text(bad)
        assert not w.run_check(unit_id=DATASET, device="cpu")["ok"]
    label.write_text(VEST + helmets)
    assert w.run_check(unit_id=DATASET, device="cpu")["ok"]


@pytest.mark.parametrize("uid", PAIRS)
def test_two_attempts_never_share_credit(tmp_path, monkeypatch, uid):
    w = LearningWorkspace(tmp_path)
    w.create_project(uid)
    key = "operator:" + uid
    first = w.load_progress()["active_attempts"][key]
    accepted = True

    def grade(task, *args, **kwargs):
        return dict(ok=accepted, status=0 if accepted else 1, check_version=w.checks[task]["version"],
                    task_id=task, exit_code=0 if accepted else 1)

    monkeypatch.setattr("smartrain.services.learn.workspace.check_task", grade)
    for _ in range(2):
        assert w.run_check(unit_id=uid)["ok"]
    assert w.status()["mastered"] == 1
    second = w.new_attempt(uid)["attempt_id"]
    assert w.run_check(unit_id=uid)["ok"]
    assert w.unit_view(uid)["phase"] == "transfer"
    assert not w.unit_view(uid)["mastered"]
    assert w.status()["mastered"] == 0
    assert w.public_progress()["completed"] == [uid]
    accepted = False
    assert not w.run_check(unit_id=uid)["ok"]
    assert uid not in w.public_progress()["mastered"]
    w.activate_attempt(uid, "operator", first)
    w = LearningWorkspace(tmp_path)
    assert w.public_progress()["mastered"] == [uid]
    w.activate_attempt(uid, "operator", second)
    assert not w.unit_view(uid)["mastered"]
    accepted = True
    assert w.run_check(unit_id=uid)["ok"]
    assert w.status()["mastered"] == 1
    assert not w.unit_view(uid, "engineer")["mastered"]


def test_learner_text_excludes_template_but_allows_links(tmp_path):
    check = LearningWorkspace(tmp_path).checks["project_capstone_review"]
    for count, ok in [(249, False), (250, True)]:
        sections = []
        for i, title in enumerate(check["readme_sections"]):
            body = "x" * (50 if i else count - 200)
            if i == 1:
                body = f"[{body}](analysis.json)"
            sections.append(f"## {title}\n<!-- learn-edit:report -->\n{body}")
        report = "\n\n".join(sections) + "\n\n```yaml\nexperiment:\n  epochs: 3\n```\n"
        (tmp_path / "README.md").write_text(report, encoding="utf-8")
        assert _validate_readme(tmp_path, check)[0] is ok


def test_pilot_never_recommends_from_mixed_or_partial_sessions():
    rows = [dict(timestamp=0, session_id="s", event="unit_opened", unit_id="u"),
            dict(timestamp=300, session_id="s", event="job_finished", unit_id="u", kind="run", device="cpu", seconds=90),
            dict(timestamp=600, session_id="s", event="job_finished", unit_id="u", kind="check", device="0", seconds=50)]
    for events in [rows, rows[:1], rows[1:], [rows[0], dict(rows[1], session_id="other")],
                   [rows[0], dict(rows[1], seconds=None)], [*rows[:2], dict(rows[2], device=None)]]:
        report = activity.pilot_report([events] * 3, {"u": {"title": "Урок"}})
        assert all(r["suggested_minutes"] is None for r in report["lessons"])
    assert activity.learner_unit_times(rows)["u"]["device"] == "mixed"
    assert activity.device_class(0) == "cuda"


@pytest.mark.parametrize("uid", [DATASET, "st_01_workspace"])
def test_candidate_edits_only_designated_target(tmp_path, uid):
    script = Path(__file__).resolve().parents[1] / "tools/learn/verify_candidate.py"
    candidate = runpy.run_path(str(script))
    w = LearningWorkspace(tmp_path)
    root = w.create_project(uid)
    target = root / (LABEL if uid == DATASET else "README.md")
    original = target.read_text(encoding="utf-8")
    candidate["transfer_edit"](w, uid)
    updated = target.read_text(encoding="utf-8")
    if uid == DATASET:
        assert updated.startswith(original) and len(updated.splitlines()) == len(original.splitlines()) + 1
    else:
        assert original.count("REPLACE_ME") == 3 and "REPLACE_ME" not in updated
        assert all(s in updated for s in ("raw_data", "datasets", "runs"))


def test_candidate_does_not_count_an_execution_failure_as_a_grading_refusal(tmp_path):
    from types import SimpleNamespace

    script = Path(__file__).resolve().parents[1] / "scripts/learn/pilot_cpu.py"
    run = runpy.run_path(str(script))["run"]
    result = dict(status=1, ok=False, exit_code=1, skipped=False, stale=False)
    job = dict(job_id="a" * 32, phase="transfer", state="failed", detail="execution failed", result=result)
    manager = SimpleNamespace(start=lambda *args, **kwargs: job)
    with pytest.raises(RuntimeError, match="expected a grading refusal"):
        run(manager, DATASET, "check", tmp_path, reject=True)
    result["exit_code"] = 0
    job["detail"] = "missing vest"
    assert run(manager, DATASET, "check", tmp_path, reject=True) is job


def test_experiment_chooses_only_a_compatible_checkpoint_of_the_current_attempt(tmp_path, monkeypatch):
    from smartrain.services.learn.credits import digest
    from smartrain.services.learn.execution_profile import execution_profile
    from smartrain.services.learn.jobs import JobManager
    from smartrain.services.learn.run_session import RunSession
    uid = "ult_02_train"
    w = LearningWorkspace(tmp_path)
    w.create_project(uid)
    first = w.load_progress()["active_attempts"]["operator:" + uid]
    profile = execution_profile(device="cpu", profile="cpu_train")
    manager = JobManager(w, RunSession())

    def job(index, kind, **overrides):
        job_id = f"{index:08x}" + "a" * 24
        root = w.state_dir / "results" / job_id[:8] / "p"
        run = root / "runs/detect/learn_train"
        (run / "weights").mkdir(parents=True)
        path = run / "weights/best.pt"
        path.write_bytes(b"fixture")
        proof = dict(signature=dict(profile_version=profile["profile_version"],
                                    parameters=dict(epochs=3, device="cpu", batch=4, seed=20261209, imgsz=64)),
                     files={"weights/best.pt": digest(path)})
        (run / "training-source.json").write_text(json.dumps(proof))
        meta = dict(job_id=job_id, attempt_id=first, unit_id=uid, track="operator", kind=kind, created_at=index,
                    device="cpu", execution_profile=profile, unit_version=w.get_unit(uid)["version"], state="passed",
                    result=dict(result_path=str(root)))
        meta.update(overrides)
        manager._jobs[job_id] = meta
        return job_id, path

    original, _ = job(1, "run")
    second, source = job(2, "check")
    job(3, "probe")
    job(4, "prepare")
    job(5, "check", device="0")
    job(6, "run", state="cancelled")
    job(7, "run", execution_profile={"id": "cpu_experiment"})
    job(8, "run", attempt_id="other")
    job(9, "check", track="engineer")
    job(10, "run")[1].unlink()
    job(11, "check")[1].write_bytes(b"changed")
    assert manager.experiment_baseline("operator")["job_id"] == second
    source.unlink()
    assert manager.experiment_baseline("operator")["job_id"] == original
    with pytest.raises(LearningError, match="Источник весов изменился"):
        manager.start("experiment", uid, "operator", source_job_id=second)
    w.new_attempt(uid)
    with pytest.raises(LearningError, match="короткое обучение"):
        manager.start("experiment", uid, "operator")
    w.activate_attempt(uid, "operator", first)
    # Hold the worker at the queue boundary, cancel before it can train.
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    queued = manager.start("experiment", uid, "operator", source_job_id=original)
    job_id = queued["job_id"]
    try:
        assert queued["input_job_ids"] == [original]
        assert queued["attempt_id"] != first
        manager.cancel(job_id)
        assert w.load_progress()["active_attempts"]["operator:" + uid] == first
        assert manager.experiment_baseline("operator")["job_id"] == original
    finally:
        manager._leases.pop(job_id).release()


def test_edit_stale_and_cancelled_checks_never_earn_credit(tmp_path, monkeypatch):
    uid = "st_01_workspace"
    w = LearningWorkspace(tmp_path)
    folder = w.create_project(uid)
    first = w.load_progress()["active_attempts"]["operator:" + uid]
    cancel = threading.Event()
    def grade(task, *args, **kwargs):
        return dict(ok=True, status=0, check_version=w.checks[task]["version"], task_id=task, exit_code=0)

    monkeypatch.setattr("smartrain.services.learn.workspace.check_task", grade)
    cancel.set()
    w.run_check(unit_id=uid, cancel_event=cancel)
    assert w.unit_view(uid)["phase"] == "practice"
    assert w.run_check(unit_id=uid, expected_input_fingerprint="other")["stale"]
    assert not w.unit_view(uid)["completed"]
    w.new_attempt(uid)
    assert w.run_check(unit_id=uid, attempt_id=first)["stale"]
    assert not w.load_progress()["requirements"]
    w.activate_attempt(uid, "operator", first)
    assert w.run_check(unit_id=uid)["ok"]
    assert w.run_check(unit_id=uid)["ok"]
    (folder / "README.md").write_text("new draft")
    view = w.unit_view(uid)
    assert view["phase"] == "transfer" and view["completed"] and not view["mastered"]
    assert view["needs_recheck"] and w.status()["mastered"] == 0


@pytest.mark.parametrize("uid", ["real_01_audit", "real_02_train", "real_03_diagnose",
                                 "own_01_data", "own_02_compare", "own_03_defend"])
def test_one_phase_uses_the_active_attempt_and_dependencies(tmp_path, uid):
    from smartrain.services.learn.credits import award, requirements

    w = LearningWorkspace(tmp_path)
    unit = w.get_unit(uid)
    key = "operator:" + uid
    first = key + ":attempt-1"
    second = key + ":attempt-2"
    data = {"active_attempts": {key: first}, "attempts": {key: [{"id": first}, {"id": second}]}}
    receipt = dict(result_id="job", input_fingerprint="dependencies", verified_at="today", phase="practice",
                   check_version=w.checks[unit["task"]]["version"])
    award(data, unit, first, receipt, False)
    assert not requirements(unit, data, key, w.checks, "dependencies")["missing"]
    assert requirements(unit, data, key, w.checks, "changed")["missing"] == ["practice"]
    data["active_attempts"][key] = second
    assert requirements(unit, data, key, w.checks, "dependencies")["missing"] == ["practice"]
