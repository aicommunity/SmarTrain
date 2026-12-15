"""Pilot journal (K7): off by default, records lesson opens and job waits, turns them into a report."""
from __future__ import annotations

import json

import pytest

from smartrain.services.learn.activity import device_class, learner_unit_times, make_event, pilot_report
from smartrain.services.learn.workspace import LearningWorkspace
from smartrain.workflows.learn import learn_cli

pytestmark = pytest.mark.learn


def _event(ts: float, event: str, session: str = "s1", **fields) -> dict:
    row = make_event(event, session, **fields)
    row["timestamp"] = ts
    return row


def test_journal_is_off_until_the_teacher_enables_it(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.record_activity("unit_opened", track="operator", unit_id="ult_01_dataset")
    assert workspace.activity_journal.count() == 0

    assert workspace.set_activity_enabled(True)["activity_enabled"] is True
    workspace.record_activity("unit_opened", track="operator", unit_id="ult_01_dataset")
    workspace.record_activity("attempt_activated", track="operator", unit_id="ult_01_dataset",
                              attempt_id="operator:ult_01_dataset:attempt-1")
    rows = workspace.activity_journal.export()
    assert [row["event"] for row in rows] == ["unit_opened", "attempt_activated"]
    assert not any("path" in key or "content" in key for row in rows for key in row)

    workspace.set_activity_enabled(False)
    workspace.record_activity("unit_opened", track="operator", unit_id="ult_02_train")
    assert workspace.activity_journal.count() == 2


def test_unknown_or_extra_fields_are_refused() -> None:
    with pytest.raises(ValueError):
        make_event("unit_opened", "s", track="operator", unit_id="x", path="C:/secret")
    with pytest.raises(ValueError):
        make_event("keystroke", "s")


def test_lesson_time_splits_waiting_from_active_and_caps_pauses() -> None:
    rows = [
        _event(0, "unit_opened", track="operator", unit_id="ult_02_train"),
        _event(300, "hint_used", track="operator", unit_id="ult_02_train", hint_index=1),
        _event(900, "job_finished", track="operator", unit_id="ult_02_train", kind="check",
               phase="practice", device="cpu", seconds=240.0, state="passed"),
        _event(900.5, "check_result", track="operator", unit_id="ult_02_train", task_id="t",
               level="practice", passed=True),
        # A 2-hour pause (lunch) counts only up to the cap.
        _event(900.5 + 7200, "unit_opened", track="operator", unit_id="ult_03_val"),
        _event(900.5 + 7260, "job_finished", track="operator", unit_id="ult_03_val", kind="run",
               phase="practice", device="cuda:0", seconds=30.0, state="passed"),
    ]
    times = learner_unit_times(rows, idle_cap_seconds=1200)
    train = times["ult_02_train"]
    assert train["open_seconds"] == pytest.approx(900.5 + 1200)
    assert train["wait_seconds"] == 240
    assert train["active_seconds"] == pytest.approx(900.5 + 1200 - 240)
    assert (train["checks"], train["checks_passed"], train["hints"], train["device"]) == (1, 1, 1, "cpu")
    assert times["ult_03_val"]["device"] == "cuda"
    assert times["ult_03_val"]["open_seconds"] == 60


def test_report_groups_by_device_and_suggests_only_with_three_learners() -> None:
    def learner(minutes: float, device: str = "cpu") -> list[dict]:
        return [
            _event(0, "unit_opened", track="operator", unit_id="ult_01_dataset"),
            _event(minutes * 60, "job_finished", track="operator", unit_id="ult_01_dataset", kind="check",
                   phase="practice", device=device, seconds=10.0, state="passed"),
        ]

    catalog = {"ult_01_dataset": {"title": "Анатомия", "duration_minutes": 30}}
    report = pilot_report([learner(18), learner(22), learner(41)], catalog, idle_cap_seconds=3600)
    (row,) = report["lessons"]
    assert (row["device"], row["learners"], row["median_minutes"], row["catalog_minutes"]) == ("cpu", 3, 22.0, 30)
    assert row["suggested_minutes"] == 20
    two = pilot_report([learner(18), learner(22, "cuda:0")], catalog)["lessons"]
    assert {item["device"] for item in two} == {"cpu", "cuda"}
    assert all(item["suggested_minutes"] is None for item in two)


def test_device_class() -> None:
    assert [device_class(name) for name in ("cpu", "cuda:0", "0", "", None)] == ["cpu", "cuda", "cuda", "unknown", "unknown"]


def test_cli_pilot_on_export_and_report(tmp_path, capsys) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["pilot", "on", "--root", str(root), "--json"])
    assert json.loads(capsys.readouterr().out)["activity_enabled"] is True
    learn_cli.main(["start", "ult_01_dataset", "--root", str(root)])
    capsys.readouterr()
    out = tmp_path / "learner1.jsonl"
    learn_cli.main(["pilot", "export", "--out", str(out), "--root", str(root), "--json"])
    assert json.loads(capsys.readouterr().out)["exported_events"] == 1
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["event"] == "unit_opened"
    learn_cli.main(["pilot", "report", str(out), "--root", str(root), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["learners"] == 1
    assert report["lessons"][0]["unit_id"] == "ult_01_dataset"
    learn_cli.main(["pilot", "report", str(out), "--root", str(root)])
    assert "ult_01_dataset" in capsys.readouterr().out


def test_a_finished_job_is_journaled_with_its_wait_time(tmp_path, monkeypatch) -> None:
    import time

    from smartrain.services.learn.jobs import JobManager
    from smartrain.services.learn.run_session import RunSession

    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.set_activity_enabled(True)
    unit = workspace.unit_view("ml_01_neural_networks", "operator")

    def fake_run_check(_task_id, **kwargs):
        time.sleep(0.05)
        return {"ok": True, "status": 0, "skipped": False, "detail": "ok", "job_id": kwargs["job_id"],
                "result_path": str(workspace.state_dir / "results" / kwargs["job_id"])}

    monkeypatch.setattr(workspace, "run_check", fake_run_check)
    manager = JobManager(workspace, RunSession(workspace.state_dir / "inspector.json"))
    answers = {q["id"]: q["options"][0]["id"] for q in unit["quiz_questions"]}
    started = manager.start("check", unit["id"], "operator", task_id=unit["task_id"], answers=answers)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        rows = [row for row in workspace.activity_journal.export() if row["event"] == "job_finished"]
        if rows:
            break
        time.sleep(0.02)
    (row,) = rows
    assert (row["unit_id"], row["kind"], row["state"]) == ("ml_01_neural_networks", "check", "passed")
    assert row["seconds"] >= 0
    assert manager.get(started["job_id"])["state"] == "passed"
