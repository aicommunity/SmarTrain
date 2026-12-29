"""Rehearse Learn updates on disposable, same-path copies of test profiles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

UNIT = "st_01_workspace"
KEY = "operator:" + UNIT
TEMPLATES = ("ult_04_predict", "st_05_analyze", "lab_02_knobs")
DRAFT = "Черновик второй проверки. Не заменять файл проекта.\n"
STATUS = ("track", "completed", "mastered", "total", "historical_mastered", "programme_revision", "previous_programme")


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    path.write_text(value, encoding="utf-8")


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): checksum(p) for p in sorted(root.rglob("*")) if p.is_file()}


def differences(before: dict, after: dict) -> list[str]:
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def seed_attempts(w) -> None:
    """Keep actual editor drafts, quiz submissions, multiple attempts and receipts in a test workspace."""
    from smartrain.services.learn import drafts

    w.save_learner_profile({"name": "Проверка обновления"})
    if not w.unit_view(UNIT, "operator")["mastered"]:
        w.create_project(UNIT, "operator")
        assert w.run_check(unit_id=UNIT, track="operator", phase="practice")["ok"]
        info = w.read_code(UNIT, "operator", "README.md")
        text = info["content"]
        for replacement in ("raw_data", "datasets", "runs"):
            text = text.replace("REPLACE_ME", replacement, 1)
        w.save_code(UNIT, text, info["sha256"], "operator", "README.md")
        assert w.run_check(unit_id=UNIT, track="operator", phase="transfer")["ok"]
    first = w.load_progress()["active_attempts"][KEY]
    second = w.new_attempt(UNIT, "operator", "README.md", "Собственные заметки.\n")
    assert second["attempt_id"] != first
    w.activate_attempt(UNIT, "operator", first)
    w.create_project(UNIT, "engineer")
    assert w.run_check(unit_id=UNIT, track="engineer", phase="practice")["ok"]
    uid = "lab_02_knobs"
    w.create_project(uid, "operator")
    questions = w.checks[w.get_unit(uid)["self_check"]]["questions"]
    answers = {q["id"]: q["correct"] for q in questions}
    assert w.self_check(uid, "operator", answers)["ok"]
    for template in TEMPLATES:
        w.create_project(template, "operator")
    opened = drafts.open_file(w, UNIT, "operator", "README.md")
    drafts.change(w, dict(id=UNIT, track="operator", path="README.md", expected_sha256=opened["sha256"],
                          content=DRAFT, editor_token=opened["editor_token"]), "draft")
    assert drafts.open_file(w, UNIT, "operator", "README.md")["draft"]["content"] == DRAFT
    assert w.read_code(UNIT, "operator", "README.md")["sha256"] == opened["sha256"]


def select_weights(w) -> None:
    """Keep the original validation credit and a separate attempt using a real training checkpoint."""
    from smartrain.services.learn.jobs import JobManager, RunSession
    from smartrain.services.learn.lesson_inputs import bind_checkpoint, checkpoint_options

    uid = "ult_03_val"
    first = w.load_progress()["active_attempts"]["operator:" + uid]
    jobs = JobManager(w, RunSession())
    options = checkpoint_options(w, jobs, uid, "operator")
    assert options, "No training result eligible for validation"
    second = w.new_attempt(uid, "operator")
    chosen = bind_checkpoint(w, jobs, uid, "operator", options[0]["job_id"])
    assert checksum(Path(second["path"]) / "inputs/checkpoint.pt") == chosen["sha256"]
    w.activate_attempt(uid, "operator", first)
    assert w.unit_view(uid, "operator")["mastered"]


def evidence(w) -> dict:
    """Capture credit identities, including both profiles, independently of display order."""
    raw = w.load_progress()
    progress = w.public_progress()
    status = w.status()
    draft = None
    if raw["active_attempts"].get(KEY) and (w.state_dir / "drafts").is_dir():
        from smartrain.services.learn import drafts

        draft = drafts.open_file(w, UNIT, "operator", "README.md").get("draft")
    state = {k: raw.get(k) for k in ("active_attempts", "attempts", "verified_files", "requirements",
                                     "quiz_history", "self_checks", "project_runs", "reset_at")}
    earned = {track: {field: sorted(data[field]) for field in ("completed", "mastered")}
              for track, data in progress["tracks"].items()}
    return dict(status={key: status.get(key) for key in STATUS}, credits=earned, records=state,
                profile=w.learner_profile(), draft=draft)


def http_probe(w) -> dict:
    from smartrain.services.learn.http_service import LearnHTTPServer, LearningService

    service = LearningService(w)
    with LearnHTTPServer(("127.0.0.1", 0), service.handler()) as server:
        server.expected_host = "127.0.0.1"
        server.origin = "http://127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            result = {}
            for name in ("progress", "profile", "status"):
                conn = HTTPConnection(*server.server_address, timeout=60)
                try:
                    conn.request("GET", "/api/" + name, headers={"Host": server.expected_host,
                                                                 "X-ST-Token": service.token, "Origin": server.origin})
                    with conn.getresponse() as response:
                        assert response.status == 200, (name, response.status)
                        result[name] = json.load(response)
                finally:
                    conn.close()
        finally:
            server.shutdown()
            thread.join()
    return result


def reopen(root: Path, out: Path) -> dict:
    """Use a fresh CLI process and HTTP service twice, including the first candidate open."""
    from smartrain.services.learn.workspace import LearningWorkspace

    first = None
    for n in (1, 2):
        command = [sys.executable, "-B", "-m", "smartrain", "learn", "status", "--root", str(root), "--json"]
        raw = subprocess.check_output(command, cwd=root.parent, env=dict(os.environ, PYTHONUTF8="1"), timeout=180)
        cli = json.loads(raw)
        write(out / f"cli-{n}.json", cli)
        w = LearningWorkspace(root)
        current = evidence(w)
        api = http_probe(w)
        write(out / f"http-{n}.json", api)
        assert Path(cli["root"]).resolve() == root.resolve()
        for data in (cli, api["status"]):
            assert {k: data.get(k) for k in STATUS} == current["status"]
        assert api["profile"]["profile"] == current["profile"]
        assert api["progress"]["active_attempts"] == current["records"]["active_attempts"]
        for track, records in current["credits"].items():
            for name, ids in records.items():
                assert sorted(api["progress"]["tracks"][track][name]) == ids
        if first is None:
            first = current
        else:
            assert first == current, differences(first, current)
    return first


def check_templates(w) -> dict:
    """Compare new attempts with candidate resources, keeping each original project unchanged."""
    from smartrain.services.learn.workspace import course_resource_path

    result = {}
    for uid in TEMPLATES:
        key = "operator:" + uid
        original = w.load_progress()["active_attempts"][key]
        old_folder = w.project_dir(uid, "operator", original)
        old = snapshot(old_folder)
        unit = w.get_unit(uid)
        target = unit["project"]["run"]["target"]
        starter = course_resource_path(unit["starter"]) / target
        new = w.new_attempt(uid, "operator")
        fresh = Path(new["path"])
        assert fresh != old_folder and (fresh / target).read_bytes() == starter.read_bytes()
        w.activate_attempt(uid, "operator", original)
        after = snapshot(old_folder)
        assert all(after.get(name) == digest for name, digest in old.items())
        assert all((old_folder / name).is_relative_to(fresh) for name in after.keys() - old.keys())
        result[uid] = dict(old=old[target], fresh=checksum(fresh / target), original=original,
                           created=new["attempt_id"])
    return result


def check_replay(w) -> dict:
    """Create a separate practice space; the original draft and credits must stay untouched."""
    from smartrain.services.learn import replays

    first = w.load_progress()["active_attempts"][KEY]
    request = dict(id=UNIT, track="operator", phase="practice", attempt_id=first)
    preview = replays.manage(w, dict(request, preview=True))
    assert not preview["replay_id"]
    original = w.project_dir(UNIT, "operator")
    before = snapshot(original)
    progress = checksum(w.progress_path)
    response = replays.manage(w, dict(request, mode="starter"))
    child = replays.open_workspace(w, response["replay_id"])
    copy = child.project_dir(UNIT, "operator")
    assert copy.is_relative_to(w.root) and copy != original
    assert (copy / "README.md").is_file() and not child.unit_view(UNIT, "operator")["mastered"]
    assert checksum(w.progress_path) == progress and snapshot(original) == before
    return dict(preview=preview, created=response)


def check_files(backup: Path, root: Path, out: Path, *, migration=False) -> None:
    """Editor opens may refresh the progress timestamp and its single rolling backup."""
    progress = ".smartrain-learn/progress.json"
    before, after = snapshot(backup), snapshot(root)
    changed = differences(before, after)
    write(out / "files.json", dict(before=before, after=after, changed=changed))
    allowed = {progress, progress + ".bak"}
    if migration:
        extra, = (root / ".smartrain-learn").glob("progress-before-edition-*.json")
        allowed.add(extra.relative_to(root).as_posix())
        assert checksum(extra) == before[progress]
    elif progress in changed or progress + ".bak" in changed:
        previous = json.loads((backup / progress).read_bytes())
        for path in (root / progress, root / (progress + ".bak")):
            data = json.loads(path.read_bytes())
            assert not set(differences(previous, data)) - {"updated_at"}, differences(previous, data)
    assert not set(changed) - allowed, changed


def check_training_copies(w, tag: str, out: Path) -> None:
    """Run the applied worker and distinguish temporary training photos from originals."""
    from smartrain.services.learn.jobs import JobManager, RunSession

    earned = evidence(w)["credits"]
    before = snapshot(w.root)
    copies = {p for p in before if p.startswith(".smartrain-learn/exp/") and p.split("/")[3:4] == ["data"]}
    assert bool(copies) == (tag == "0.0.15"), "Unexpected source training-copy inventory"
    manager = JobManager(w, RunSession())
    # A check grades the existing report in-process. Cleanup runs when the worker exits.
    job = manager.start("run", "real_01_audit", "operator", device="cpu")
    start = time.monotonic()
    while job["state"] in {"running", "queued"}:
        if time.monotonic() - start > 180:
            manager.cancel(job["job_id"])
            raise TimeoutError("Timed out running the applied lesson")
        time.sleep(0.2)
        job = manager.get(job["job_id"])
    assert job["state"] == "passed", job["state"]
    assert job["kind"] == "run" and job["exit_code"] == 0
    assert "smartrain.services.learn.applied_worker" in job["command"]
    after = snapshot(w.root)
    removed = before.keys() - after.keys()
    write(out / "training-copies.json", dict(job=job["job_id"], command=job["command"], exit_code=job["exit_code"],
                                            removed=sorted(removed), expected=sorted(copies)))
    assert removed == copies, "Unexpected files removed or stale photo copies retained"
    for name in before.keys() - copies:
        if name.endswith((".pt", ".jpg", ".jpeg", ".png", "learn-result.json")):
            assert before[name] == after[name], name
    assert w.status()["mastered"] == 24
    assert evidence(w)["credits"] == earned


def clone(source: Path, target: Path) -> None:
    """Never silently merge a snapshot into pre-existing work."""
    if not (source / ".smartrain-learn/progress.json").is_file():
        raise ValueError(f"No source progress: {source}")
    if target.exists() or target.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Expected a fresh profile destination: {target}")
    shutil.copytree(source, target)
