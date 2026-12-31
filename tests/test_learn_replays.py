"""Practice copies must be independent of both a student's next edit and their marks."""

import json
import time
from pathlib import Path

import pytest

from smartrain.services.learn import drafts, replays
from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.jobs import WorkspaceJobLease
from smartrain.services.learn.storage import storage_status
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn
ST1 = "st_01_workspace"
TRACK = "operator"


@pytest.fixture
def lesson(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    ws = LearningWorkspace(tmp_path / "learn")
    ws.save_learner_profile({"name": "Ученик"})
    ws.create_project(ST1, TRACK)
    result = ws.run_check(unit_id=ST1, track=TRACK, device="cpu")
    assert result["ok"], result
    args = dict(id=ST1, track=TRACK, phase="practice", attempt_id=result["attempt_id"])
    return ws, args


def _draft(ws, content):
    file = drafts.open_file(ws, ST1, TRACK, "README.md")
    return dict(id=ST1, track=TRACK, path="README.md", content=content, editor_token=file["editor_token"],
                expected_sha256=file["sha256"])


def test_draft_replay_restart_and_no_credit(lesson):
    ws, args = lesson
    drafts.change(ws, _draft(ws, "main-text"), "draft")
    before = ws.progress_path.read_bytes()
    source = ws.project_dir(ST1, TRACK) / "README.md"
    original = source.read_bytes()
    info = replays.manage(ws, dict(args, preview=True))
    assert info["options"] == {"starter": "", "solution": ""}
    jid = ws.unit_view(ST1, TRACK)["requirements"]["earned"]["practice"]["job_id"]
    assert replays.review(ws, dict(args, job_id=jid))["job_id"] == jid
    with pytest.raises(LearningError):
        replays.review(ws, dict(args, job_id="0" * 32))
    rid = replays.manage(ws, dict(args, mode="solution"))["replay_id"]
    service = LearningService(ws)
    target = service._target("/api/code", dict(args, replay_id=rid))
    child = target.workspace
    assert target._unit_view(ST1, TRACK)["phase"] == "practice"
    assert service._unit_view(ST1, TRACK)["phase"] == "transfer"
    with pytest.raises(LearningError):
        drafts.change(child, _draft(ws, "wrong editor"), "save")
    queued = _draft(child, "my experiment")
    drafts.change(child, queued, "draft")
    with pytest.raises(LearningError):
        drafts.change(child, queued, "save")
    resumed = replays.open_workspace(LearningWorkspace(ws.root), rid)
    assert drafts.open_file(resumed, ST1, TRACK, None)["draft"]["content"] == "my experiment"
    drafts.change(resumed, _draft(resumed, "my experiment"), "save")
    assert source.read_bytes() == original
    assert drafts.open_file(ws, ST1, TRACK, None)["draft"]["content"] == "main-text"
    job = target.jobs.start("check", ST1, TRACK, device="cpu")
    limit = time.monotonic() + 60
    while job["state"] in ("queued", "running") and time.monotonic() < limit:
        time.sleep(0.1)
        job = target.jobs.get(job["job_id"])
    assert job["state"] == "passed", job
    assert job["result"]["level"] == "replay"
    assert (resumed.state_dir / "passed.json").is_file()
    assert not resumed.load_progress().get("requirements")
    assert child.unit_view(ST1, TRACK)["phase"] == "practice"
    assert not service.jobs.list_jobs(unit_id=ST1)
    assert ws.progress_path.read_bytes() == before
    assert storage_status(ws, service.jobs)["replays_bytes"] > 0


def test_replay_replacement_requires_unchanged_preview(lesson, monkeypatch):
    ws, args = lesson
    with pytest.raises(LearningError):
        replays.manage(ws, dict(args, phase="transfer", mode="starter"))
    rid = replays.manage(ws, dict(args, mode="starter"))["replay_id"]
    child = replays.open_workspace(ws, rid)
    with pytest.raises(LearningError):
        replays.manage(ws, dict(args, mode="solution"))
    info = replays.manage(ws, dict(args, preview=True))
    replace = dict(args, mode="solution", replace_id=rid, fingerprint=info["fingerprint"])
    drafts.change(child, _draft(child, "Don't discard this"), "draft")
    with pytest.raises(LearningError):
        replays.manage(ws, replace)
    with WorkspaceJobLease(child), pytest.raises(LearningError):
        replays.manage(ws, replace)
    replace["fingerprint"] = replays.manage(ws, dict(args, preview=True))["fingerprint"]

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(replays.replay_inputs, "prepare", fail)
        with pytest.raises(OSError):
            replays.manage(ws, replace)
    assert replays.open_workspace(ws, rid).root == child.root
    assert drafts.open_file(child, ST1, TRACK, None)["draft"]["content"] == "Don't discard this"
    queued = _draft(child, "late change from another tab")
    replacement = replays.manage(ws, replace)["replay_id"]
    assert replacement != rid
    with pytest.raises(LearningError):
        replays.open_workspace(ws, rid)
    with pytest.raises(LearningError):
        drafts.change(child, queued, "draft")
    assert not child.root.exists()


def test_replay_fails_closed_after_reset_and_for_wrong_requests(lesson):
    ws, args = lesson
    service = LearningService(ws)
    rid = replays.manage(ws, dict(args, mode="starter"))["replay_id"]
    for path, body in [("/api/unit", dict(id="ult_01_dataset")), ("/api/unit", dict(track="engineer")),
                       ("/api/new-attempt", {}), ("/api/check", dict(id="unknown")),
                       ("/api/jobs", dict(kind="experiment")), ("/api/code/save", {}),
                       ("/api/code/draft", dict(replay_id="../work"))]:
        with pytest.raises(LearningError):
            service._target(path, {"replay_id": rid, **body}, post=True)
    service._target("/api/unit", dict(replay_id=rid))
    ws.reset_progress()
    with pytest.raises(LearningError):
        service._target("/api/unit", dict(replay_id=rid))


def test_missing_replay_is_recoverable_without_deleting_unknown_files(lesson):
    ws, args = lesson
    rid = replays.manage(ws, dict(args, mode="starter"))["replay_id"]
    root = replays.open_workspace(ws, rid).root
    (root / "p").rename(root / "preserve")
    assert replays.manage(ws, dict(args, preview=True))["replay_id"] is None
    assert replays.manage(ws, dict(args, mode="starter"))["replay_id"] != rid
    assert (root / "preserve" / "README.md").is_file()


def test_theory_is_attempt_scoped_and_independent(lesson):
    ws, _ = lesson
    key = f"{TRACK}:{ST1}"

    def status():
        return next(x for x in ws.list_units(TRACK) if x["id"] == ST1)

    before = ws.load_progress()
    assert status()["theory"] == {"submitted": False}
    check = ws.checks[ws.units[ST1]["self_check"]]
    for count in (0, len(check["questions"]), 2):
        answers = {q["id"]: next(o["id"] for o in q["options"]
                                 if (o["id"] == q["correct"]) == (index < count))
                   for index, q in enumerate(check["questions"])}
        result = ws.self_check(ST1, TRACK, answers)
        assert result["correct"] == status()["theory"]["correct"] == count
        assert status()["completed"] and not status()["mastered"]
        assert ws.load_progress()["requirements"] == before["requirements"]
    assert "diagnostics" not in status()["theory"]
    data = ws.load_progress()
    data["self_checks"][key]["editorial_version"] += 1
    ws.save_progress(data)
    assert not status()["theory"]["submitted"]
    data["self_checks"][key]["editorial_version"] -= 1
    ws.save_progress(data)
    ws.new_attempt(ST1, TRACK)
    assert not status()["theory"]["submitted"]
    assert len([u for u in ws.list_units(TRACK) if u["theory"]]) == 20
    assert len(json.loads(ws.progress_path.read_text(encoding="utf-8"))["self_checks"]) == 1


def test_replay_open_project_folder_short_results_and_global_stop(lesson, monkeypatch):
    from smartrain.services.learn import file_manager, replay_inputs
    from smartrain.services.learn.result_layout import REPLAY_ID_LENGTH, REPLAY_RESULTS_DIRNAME

    ws, args = lesson
    rid = replays.manage(ws, dict(args, mode="starter"))["replay_id"]
    assert len(rid) == REPLAY_ID_LENGTH
    service = LearningService(ws)
    target = service._target("/api/project/open", dict(args, replay_id=rid), post=True)
    child = target.workspace

    opened: list[tuple[Path, Path | None]] = []
    monkeypatch.setattr(file_manager, "show", lambda folder, selected=None: (
        opened.append((folder, selected)),
        {"opened": True, "path": str(folder), "foreground": True},
    )[1])
    response = child.open_project_folder(ST1, TRACK, rid)
    assert response["opened"] is True
    assert opened == [(child.root / "p", None)]
    with pytest.raises(LearningError):
        child.open_project_folder(ST1, TRACK, "wrong-attempt")

    result = child.run_check(unit_id=ST1, track=TRACK, device="cpu")
    assert result["ok"]
    result_root = Path(result["result_path"])
    assert result_root.parent.parent == (child.root / REPLAY_RESULTS_DIRNAME).resolve()
    resolved_folder, resolved_job = replay_inputs.saved_result(child.root, result["job_id"])
    assert resolved_folder == result_root and resolved_job["job_id"] == result["job_id"]

    cancelled: list[str] = []
    monkeypatch.setattr(target.jobs, "active_job", lambda: {"job_id": "replay-job", "state": "running"})
    monkeypatch.setattr(target.jobs, "cancel_active", lambda: (
        cancelled.append("replay-job"),
        {"job_id": "replay-job", "state": "cancelled"},
    )[1])
    stopped = service.cancel_all_active()
    assert cancelled == ["replay-job"]
    assert stopped["state"] == "cancelled"
