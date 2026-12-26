"""Photo copies and trained weights of the applied lessons must not pile up out of sight."""
from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

import pytest

from smartrain.services.learn import applied_model
from smartrain.services.learn.applied import AUDIT, DATA
from smartrain.services.learn.applied_data import capture, digest, save
from smartrain.services.learn.applied_storage import discard_copies
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.storage import cleanup_experiments, storage_status
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn
FIX = runpy.run_path(str(Path(__file__).with_name("learn_applied_solutions.py")))


def trained(ws, name, *, copies=False, finished=True):
    run = ws.state_dir / "exp" / name
    weights = run / "fit/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights " + name.encode())
    if copies:
        (run / "data").mkdir()
        (run / "data/photo.jpg").write_bytes(b"private photo")
    if finished:
        save(run / "source.json", {"weights": f"exp/{name}/fit/weights/best.pt"})
    return run


@pytest.mark.parametrize("fails", [False, True])
def test_training_keeps_only_finished_weights(tmp_path, monkeypatch, fails):
    import ultralytics

    ws = LearningWorkspace(tmp_path / "learn")
    folder = ws.create_project(DATA)
    FIX["source"](folder)
    originals = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    passport, frames = capture(folder)
    base = tmp_path / "yolo11n.pt"
    base.write_bytes(b"stub")
    monkeypatch.setattr(applied_model, "verified_cached_model", lambda *_: base)
    monkeypatch.setattr(applied_model, "PINNED_MODELS", {"yolo11n.pt": {"sha256": digest(base)}})

    class Model:
        def __init__(self, _):
            pass

        def train(self, *, data, project, name, **_):
            assert list(Path(data).parent.rglob("*.jpg")) or list(Path(data).parent.rglob("*.png"))
            if fails:
                raise RuntimeError("no memory")
            best = Path(project) / name / "weights/best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"trained")

    monkeypatch.setattr(ultralytics, "YOLO", Model)
    arguments = (ws, "attempt", passport, frames, dict(imgsz=192, epochs=1, conf=.1), "cpu")
    exp = ws.state_dir / "exp"
    if fails:
        with pytest.raises(RuntimeError, match="no memory"):
            applied_model.train(*arguments)
        assert not [p for p in exp.rglob("*") if p.is_file()]
    else:
        record = applied_model.train(*arguments)
        assert applied_model.weights(ws, record).read_bytes() == b"trained"
        assert not list(exp.glob("*/data"))
        # The saved weights are enough to evaluate the same experiment again.
        assert applied_model.train(*arguments) == record
    assert {p: p.read_bytes() for p in originals} == originals


def test_copies_of_stopped_and_older_training_are_removed(tmp_path):
    ws = LearningWorkspace(tmp_path)
    finished = trained(ws, "0" * 12, copies=True)
    stopped = trained(ws, "1" * 12, copies=True, finished=False)
    other = ws.state_dir / "exp/cache"
    other.mkdir()
    discard_copies(ws)
    assert (finished / "fit/weights/best.pt").is_file() and not (finished / "data").exists()
    assert not stopped.exists() and other.is_dir()


def test_stopping_a_job_removes_its_photo_copies(tmp_path, monkeypatch):
    ws = LearningWorkspace(tmp_path / "learn")
    copies = ws.state_dir / "exp" / ("a" * 12) / "data"
    code = f"import pathlib, time; p = pathlib.Path({str(copies)!r}); p.mkdir(parents=True); " \
           "(p / 'photo.jpg').write_bytes(b'private'); print('ready', flush=True); time.sleep(120)"
    monkeypatch.setattr(ws, "run_argv", lambda *_: [sys.executable, "-c", code])
    manager = JobManager(ws, RunSession())
    job = manager.start("run", AUDIT, "operator")
    deadline = time.monotonic() + 60
    while not (copies / "photo.jpg").is_file():
        assert time.monotonic() < deadline and manager.get(job["job_id"])["state"] in {"queued", "running"}
        time.sleep(.05)
    manager.cancel(job["job_id"])
    while manager.get(job["job_id"])["state"] in {"queued", "running"}:
        assert time.monotonic() < deadline
        time.sleep(.05)
    assert manager.get(job["job_id"])["state"] == "cancelled"
    assert not copies.parent.exists()


def test_cleanup_offers_only_weights_without_reports(tmp_path):
    ws = LearningWorkspace(tmp_path)
    manager = JobManager(ws, RunSession())
    used, unused = trained(ws, "a" * 12), trained(ws, "b" * 12)
    receipt = ws.state_dir / "applied/receipt.json"
    save(receipt, {"weights": {f"exp/{used.name}/fit/weights/best.pt": "sha"}, "files": {}})
    status = storage_status(ws, manager)
    plan = cleanup_experiments(ws, manager)
    assert [Path(item["path"]) for item in plan["files"]] == [unused]
    assert 0 < status["unused_experiments_bytes"] == plan["bytes"] < status["experiments_bytes"]

    with pytest.raises(LearningError) as err:
        cleanup_experiments(ws, manager, dry_run=False, fingerprint="outdated")
    assert err.value.status == 409 and unused.is_dir()
    result = cleanup_experiments(ws, manager, dry_run=False, fingerprint=plan["fingerprint"])
    assert result["bytes"] == plan["bytes"] and not result["remaining"]
    assert used.is_dir() and not unused.exists()
    assert storage_status(ws, manager)["unused_experiments_bytes"] == 0

    # Nothing is offered or removed when it is unclear which weights a report needs.
    trained(ws, "c" * 12)
    receipt.write_text("{", encoding="utf-8")
    assert storage_status(ws, manager)["unused_experiments_bytes"] == 0
    with pytest.raises(LearningError, match="Ничего не удалено"):
        cleanup_experiments(ws, manager)
    assert used.is_dir()
