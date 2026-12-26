"""Reproduce the upgrade matrix using the local 0.0.13 and 0.0.14 Git tags.

Run from the repository with its venv. Only fresh folders under tmp are used.
The tagged workspace writes receipts, while synthetic grader outputs stand in
for model training and exercise execution. This is a state compatibility test.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UNIT = "st_01_workspace"
KEY = "operator:" + UNIT


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    path.write_text(value, encoding="utf-8")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): checksum(p) for p in root.rglob("*") if p.is_file()}


def legacy_outputs(root, uid, transfer):
    """Minimal 0.0.13 examples for all seven readers, with inert checkpoint bytes."""
    size = 96 if transfer else 64
    name = "learn_transfer" if transfer else "learn_demo"
    runs = root / "runs/detect"
    if uid == "ult_02_train":
        base = runs / "learn_train"
        write(base / "args.yaml", dict(data="dataset/data.yaml", imgsz=size, epochs=3, batch=4,
                                       device="cpu", model="learn.pt"))
        write(base / "results.csv", "epoch,metrics/mAP50(B)\n1,0.5\n")
        write(base / "weights/best.pt", "fixture")
        write(base / "training-source.json", {})
    elif uid in ("ult_03_val", "ult_04_predict"):
        weights = "runs/detect/learn_train/weights/best.pt"
        write(root / weights, "fixture")
        info = dict(checkpoint=weights, checkpoint_sha256=checksum(root / weights))
        if uid == "ult_03_val":
            write(runs / "learn_val/validation_report.json", dict(info, imgsz=size, device="cpu", per_class=[]))
        else:
            results = dict(conf=0.25, frames=[dict(name="1.jpg", sha256="test", boxes=[])],
                           summary=dict(empty=1, total=0, classes={}))
            write(runs / "learn_predict_comparison/prediction_report.json",
                  dict(info, baseline=results, selected=dict(results, conf=0.01 if transfer else 0.25)))
    elif uid == "st_02_scan":
        entry = dict(elements_count=36, classes={"helmet": 0, "vest": 1},
                     data_path="datasets/" + name, source_ref="raw_data/" + name)
        write(root / "datasets/datasets_info.json", {name: entry})
        write(root / "datasets/datasets_scan_summary.json", {})
        write(root / "datasets" / name / "dataset_passport.json", {})
        write(root / "raw_data" / name / "dataset_manifest.json", {})
    elif uid == "st_05_analyze":
        pair = {f"imgsz_{s}": f"runs/learn_demo/run{s}" for s in (64, 96)}
        write(root / "analytics/comparison_runs.json", pair)
        write(root / "analytics/runs_summary.csv",
              "run_name,dataset_hash,training_ok,train_best_metrics/mAP50-95(B),train_last_metrics/mAP50-95(B)\n"
              "run64,data,True,0.3,0.3\nrun96,data,True,0.4,0.4\n")
        write(root / "analysis_answer.json", {})
        for folder in pair.values():
            for file in ("training_metadata.json", "train-ultralytics/args.yaml", "train-ultralytics/results.csv"):
                write(root / folder / file, {})
    elif uid == "lab_01_prep":
        for name in ("raw_data/prep_source", "datasets/prep_demo"):
            write(root / name / "data.yaml", {})
            write(root / name / "train/images/a.jpg", "fixture")
            write(root / name / "train/labels/a.txt", "1 0.5 0.5 0.1 0.1")
        write(root / "datasets/prep_demo/balance_manifest.json", dict(strategy="oversample" if transfer else "copy"))
    elif uid == "lab_02_knobs":
        write(runs / "knob_comparison.json", dict(runs=[
            dict(imgsz=s, time_s=1, metrics={"mAP50(B)": 0.5}) for s in (64, 128 if transfer else 96)]))
        for name in ("knob_a", "knob_b"):
            for file in ("args.yaml", "results.csv", "weights/best.pt", "training-source.json"):
                write(runs / name / file, {})


def tagged(root, tag, action):
    from smartrain.services.learn import workspace

    assert Path(workspace.__file__).is_relative_to(root.parent / tag), workspace.__file__
    w = workspace.LearningWorkspace(root)
    if action != "seed":
        if action == "restored":
            assert len(w.load_progress()["tracks"]["operator"]["mastered"]) == 18
        return
    assert len(w.units) == 18
    shutil.copytree(root, root.with_name("empty"))
    if hasattr(w, "save_learner_profile"):
        w.save_learner_profile({"name": "Проверка обновления"})
    # Keep the original result persistence, versioning and project contents.
    # Only the expensive grader and mandatory quiz input are substituted.
    def grade(task, folder, **kwargs):
        workdir = kwargs["workdir"] / "p"
        workdir.mkdir(parents=True)
        if tag == "0.0.13":
            legacy_outputs(workdir, uid, task == w.units[uid].get("transfer_task"))
        check = w.checks[task]
        return dict(ok=True, status=0, skipped=False, exit_code=0, task_id=task, kind=check["kind"],
                    check_version=check["version"], workdir=str(workdir))

    workspace.check_task = grade
    w.require_answers = lambda *_: None
    if tag == "0.0.14":
        from smartrain.services.learn import capstone
        capstone.grade = lambda *a: dict(ok=True, status=0, skipped=False, exit_code=0, kind="project")
    uid = UNIT
    w.run_check(unit_id=uid, track="engineer")
    w.run_check(unit_id=uid, track="operator")
    shutil.copytree(root, root.with_name("partial"))
    w.run_check(unit_id=uid, track="operator")
    first = w.load_progress()["active_attempts"][KEY]
    w.new_attempt(uid, "operator")
    w.run_check(unit_id=uid, track="operator", phase="practice")
    w.activate_attempt(uid, "operator", first)
    for uid, unit in w.units.items():
        if uid == UNIT:
            continue
        # Match the published UI, which creates an attempt when opening the
        # exercise, before the first check. The 0.0.14 CLI could omit it.
        w.create_project(uid, "operator")
        w.run_check(unit_id=uid, track="operator")
        if unit.get("transfer_task"):
            w.run_check(unit_id=uid, track="operator", phase="transfer")
    assert len(w.load_progress()["tracks"]["operator"]["mastered"]) == 18
    shutil.copytree(root, root.with_name("full"))
    w.reset_progress()
    root.rename(root.with_name("reset"))


def run_tag(root, tag, action):
    env = dict(os.environ, PYTHONPATH=str(root.parent / tag), PYTHONDONTWRITEBYTECODE="1",
               SMART_TRAIN_LEARN_ROOT=str(root), SMART_TRAIN_LEARN_DEVICE="cpu", PYTHONUTF8="1")
    code = "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['tagged'](pathlib.Path(sys.argv[2]),*sys.argv[3:])"
    subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(root), tag, action],
                   env=env, cwd=root.parent, check=True)


def exercise(root, tag, intermediate, case):
    from smartrain.services.learn import credits, programme
    from smartrain.services.learn.workspace import LearningError, LearningWorkspace

    source = "full" if case in {"changed", "lost"} else case
    shutil.copytree(root.with_name(source), root)
    if intermediate:
        run_tag(root, "0.0.14", "open")
    state = root / ".smartrain-learn"
    before = json.loads((state / "progress.json").read_text(encoding="utf-8"))
    if case == "changed":
        write(Path(before["attempts"][KEY][0]["path"]) / "README.md", "Изменено после зачёта")
    if case == "lost":
        job_id = before["verified_files"]["operator:st_03_merge"]["result_id"]
        report = state / "results" / job_id[:8] / "p/learn-result.json"
        report.rename(report.with_suffix(".missing"))
    files = snapshot(root)
    name = ("via14-" if intermediate else "direct-") + case
    write(root.parent / (name + "-before.json"), {"path": str(root), "sha256": files})
    w = LearningWorkspace(root)
    status = w.status()
    assert status["total"] == 24 and not w.unit_view("own_03_defend")["mastered"]
    assert w.load_progress()["active_attempts"] == before["active_attempts"]
    backups = list(state.glob("progress-before-edition-*.json"))
    assert len(backups) == 1 and checksum(backups[0]) == files[".smartrain-learn/progress.json"]
    assert LearningWorkspace(root).status() == status
    assert len(list(state.glob("progress-before-edition-*.json"))) == 1
    if tag == "0.0.14" and case != "empty":
        assert w.learner_profile()["name"] == "Проверка обновления"
    after = snapshot(root)
    for file, digest in files.items():
        if file not in {".smartrain-learn/progress.json", ".smartrain-learn/progress.json.bak"}:
            assert after[file] == digest, file
    if case in ("empty", "reset"):
        assert not status["mastered"] and not status["completed"] and not status["previous_programme"]
    elif case == "partial":
        assert status["completed"] == 1 and status["mastered"] == 0
        assert w.unit_view(UNIT)["phase"] == "transfer"
    else:
        previous = status["previous_programme"]
        assert previous["complete"] and previous["version"] == tag, previous
        expected = 16 if tag == "0.0.14" else 9
        if case in {"changed", "lost"}:
            expected -= 1
            assert not w.unit_view(UNIT if case == "changed" else "st_03_merge")["mastered"]
        assert status["mastered"] == expected, (status["mastered"], w.public_progress()["mastered"])
        assert not w.unit_view("ult_01_dataset")["mastered"] and not w.unit_view("project_capstone")["mastered"]
        assert not w.unit_view(UNIT, "engineer")["mastered"]
        if case == "full":
            first, second = before["attempts"][KEY]
            w.activate_attempt(UNIT, "operator", second["id"])
            assert not w.unit_view(UNIT)["mastered"]
            w.activate_attempt(UNIT, "operator", first["id"])
            assert w.unit_view(UNIT)["mastered"]
            if tag == "0.0.13":
                for uid in credits.LEGACY:
                    prior = before["active_attempts"]["operator:" + uid]
                    args = uid, "operator", prior
                    plan = w.upgrade(*args)
                    assert not plan["missing"], (uid, plan)
                    old_file = w.project_dir(uid) / w.units[uid]["project"]["run"]["target"]
                    original = old_file.read_bytes()
                    old_file.write_bytes(original + b"\n# test\n")
                    try:
                        w.upgrade(*args, expected=plan["plan"], preview=False)
                    except LearningError:
                        pass
                    else:
                        raise AssertionError("A stale preview was accepted")
                    old_file.write_bytes(original)
                    new = w.upgrade(*args, expected=w.upgrade(*args)["plan"], preview=False)
                    assert new["unit"]["requirements"]["missing"] == ["code"]
                    assert checksum(old_file) == hashlib.sha256(original).hexdigest()
            else:
                assert all(w.unit_view(uid)["mastered"] for uid in credits.LEGACY)
            assert all(w.unit_view(uid)["mastered"] for uid, (_, _, phase) in programme.EDITION_14.items()
                       if phase and uid not in credits.LEGACY and uid != "ult_01_dataset")
            restored = LearningWorkspace(root)
            assert restored.status()["previous_programme"] == previous
            reset = restored.reset_progress()
            assert Path(reset["backup"]).is_file() and not LearningWorkspace(root).status()["mastered"]
    root.rename(root.with_name(name))
    if case == "full":
        shutil.copytree(root.with_name("full"), root)
        assert snapshot(root) == snapshot(root.with_name("full"))
        run_tag(root, tag, "restored")
        root.rename(root.with_name(name + "-restored"))
    return dict(tag=tag, via14=intermediate, case=case, files=len(files), mastered=status["mastered"],
                completed=status["completed"], previous=status["previous_programme"])


def main():
    sys.path.insert(0, str(REPO))
    (REPO / "tmp").mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="u", dir=REPO / "tmp"))
    print(base, flush=True)
    start = time.monotonic()
    results = []
    for tag in ("0.0.13", "0.0.14"):
        folder = base / tag[-2:]
        folder.mkdir()
        root = folder / "work"
        for package in sorted({tag, "0.0.14"}):
            archive = folder / (package + ".zip")
            subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), package, "smartrain"],
                           cwd=REPO, check=True)
            with zipfile.ZipFile(archive) as source:
                source.extractall(folder / package)
        run_tag(root, tag, "seed")
        for via14 in ((False, True) if tag == "0.0.13" else (False,)):
            for case in ("empty", "partial", "full", "changed", "lost", "reset"):
                result = exercise(root, tag, via14, case)
                results.append(result)
                print(tag, "via14" if via14 else "direct", case, result["mastered"], flush=True)
                write(base / "matrix.json", {"seconds": time.monotonic() - start, "results": results})


if __name__ == "__main__":
    main()
