"""Reproduce Learn upgrades using the local 0.0.13 through 0.0.16 Git tags.

Run from the repository with its venv. The legacy matrix substitutes controlled
grader outputs. Current profiles use actual checks. Pass --model PATH_TO_YOLO11N
with learn-export installed for full 24-lesson training on both recent tags.
"""
from __future__ import annotations

import argparse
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

from upgrade_profiles import (
    KEY,
    UNIT,
    check_files,
    check_replay,
    check_templates,
    check_training_copies,
    checksum,
    clone,
    evidence,
    reopen,
    seed_attempts,
    select_weights,
    snapshot,
    write,
)

REPO = Path(__file__).resolve().parents[2]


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


def tagged(root, tag, action, out):
    from smartrain.services.learn import workspace

    out = Path(out)
    assert Path(workspace.__file__).is_relative_to(root.parent / tag), workspace.__file__
    w = workspace.LearningWorkspace(root)
    if action in {"empty", "partial", "reset", "full", "inspect"}:
        assert len(w.units) == 24
        if action in {"partial", "reset", "full"}:
            if action == "full":
                assert w.status()["mastered"] == 24
                select_weights(w)
            seed_attempts(w)
            if action == "reset":
                w.reset_progress()
        write(out, evidence(w))
        return
    if action != "seed":
        if action == "restored":
            write(out, w.status())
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


def environment(root, source):
    return dict(os.environ, PYTHONPATH=os.pathsep.join([str(source), str(Path(__file__).parent)]),
                PYTHONDONTWRITEBYTECODE="1", SMART_TRAIN_LEARN_ROOT=str(root),
                SMART_TRAIN_LEARN_DEVICE="cpu", PYTHONUTF8="1", SMART_TRAIN_LEARN_CPU_THREADS="1",
                YOLO_CONFIG_DIR=str(root.parent / "ultralytics"), YOLO_AUTOINSTALL="False",
                MPLCONFIGDIR=str(root.parent / "mpl"), NO_ALBUMENTATIONS_UPDATE="1")


def run_tag(root, tag, action, out=None):
    env = environment(root, root.parent / tag)
    code = "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['tagged'](pathlib.Path(sys.argv[2]),*sys.argv[3:])"
    subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(root), tag, action, str(out)],
                   env=env, cwd=root.parent, check=True)


def exercise(root, tag, intermediate, case):
    from smartrain.services.learn import credits, programme
    from smartrain.services.learn.workspace import LearningError, LearningWorkspace

    source = "full" if case in {"changed", "lost"} else case
    clone(root.with_name(source), root)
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
    name = ("via14-" if intermediate else "direct-") + case
    version = "0.0.14" if intermediate else tag
    original_status = root.with_name(name + "-status.json")
    run_tag(root, version, "restored", original_status)
    files = snapshot(root)
    backup = root.with_name(name + "-backup")
    clone(root, backup)
    assert snapshot(backup) == files
    write(root.parent / (name + "-before.json"), {"path": str(root), "sha256": files})
    opened = reopen(root, root.with_name(name + "-open"))
    w = LearningWorkspace(root)
    status = opened["status"]
    assert status["total"] == 24 and not w.unit_view("own_03_defend")["mastered"]
    assert w.load_progress()["active_attempts"] == before["active_attempts"]
    backups = list(state.glob("progress-before-edition-*.json"))
    assert len(backups) == 1 and checksum(backups[0]) == files[".smartrain-learn/progress.json"]
    assert LearningWorkspace(root).status() == w.status()
    assert len(list(state.glob("progress-before-edition-*.json"))) == 1
    if tag == "0.0.14" and case != "empty":
        assert w.learner_profile()["name"] == "Проверка обновления"
    check_files(backup, root, root.with_name(name + "-open"), migration=True)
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
    clone(backup, root)
    assert snapshot(root) == files
    restored = root.parent / (name + "-rollback.json")
    run_tag(root, version, "restored", restored)
    assert json.loads(restored.read_bytes()) == json.loads(original_status.read_bytes())
    if case == "full":
        assert json.loads(restored.read_bytes())["historical_mastered"] == 18
    root.rename(root.with_name(name + "-restored"))
    return dict(tag=tag, via14=intermediate, case=case, files=len(files), mastered=status["mastered"],
                completed=status["completed"], previous=status["previous_programme"])


def current(root: Path, tag: str, case: str, *, model: Path | None = None) -> dict:
    from smartrain.services.learn.workspace import LearningWorkspace

    report = root.with_name(case + "-evidence")
    report.mkdir()
    original = report / "before.json"
    if case == "full":
        assert model is not None
        source = root.parent / tag
        subprocess.run([sys.executable, source / "scripts/learn/pilot_cpu.py", root, report / "pilot"],
                       env=dict(environment(root, source), LEARN_PILOT_MODEL=str(model)), cwd=root.parent, check=True)
    if case == "chain":
        clone(root.with_name("full"), root)
        run_tag(root, tag, "restored", report / "source14.json")
    elif case == "missing":
        clone(root.with_name("partial-source"), root)
        raw = json.loads((root / ".smartrain-learn/progress.json").read_bytes())
        job = raw["requirements"][raw["active_attempts"][KEY]]["practice"]["job_id"]
        (root / ".smartrain-learn/results" / job[:8] / "p/README.md").rename(report / "removed-readme.md")
        run_tag(root, tag, "inspect", original)
    else:
        run_tag(root, tag, case, original)
    backup = root.with_name(case + "-source")
    root.rename(backup)
    clone(backup, root)
    files = snapshot(backup)
    assert snapshot(root) == files
    if case == "chain":
        run_tag(root, "0.0.15", "inspect", original)
        via16 = report / "via16.json"
        run_tag(root, "0.0.16", "inspect", via16)
        assert json.loads(via16.read_bytes()) == json.loads(original.read_bytes())
    before = json.loads(original.read_bytes())
    after = reopen(root, report)
    write(report / "after.json", after)
    assert after == before, (tag, case, "attempts, credits or profile changed")
    assert after["status"]["mastered"] == {"full": 24, "chain": 16, "partial": 1, "missing": 1}.get(case, 0)
    check_files(backup, root, report, migration=case == "chain")
    if case in {"partial", "full", "missing"}:
        w = LearningWorkspace(root)
        replay = check_replay(w)
        assert bool(replay["preview"]["options"]["solution"]) == (case == "missing")
        write(report / "replay.json", replay)
        write(report / "templates.json", check_templates(w))
        if case == "full":
            check_training_copies(w, tag, report)
    # Archive candidate work, then restore the entire source with its original absolute paths.
    root.rename(root.with_name(case + "-candidate"))
    clone(backup, root)
    assert snapshot(backup) == snapshot(root) == files
    rollback = report / "rollback.json"
    run_tag(root, tag, "restored" if case == "chain" else "inspect", rollback)
    restored = json.loads(rollback.read_bytes())
    if case == "chain":
        assert restored == json.loads((report / "source14.json").read_bytes())
        assert restored["historical_mastered"] == restored["total"] == 18
    else:
        assert restored == before
    root.rename(root.with_name(case + "-restored"))
    return dict(tag=tag, case=case, files=len(files), rollback=True, **after["status"])


def extract(folder, tag):
    archive = folder / (tag + ".zip")
    pilot = ["scripts/learn/pilot_cpu.py", "tests/learn_pilot_solutions.py", "tests/learn_applied_solutions.py"]
    paths = ["smartrain", *(pilot if tag in {"0.0.15", "0.0.16"} else [])]
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), tag, *paths], cwd=REPO, check=True)
    with zipfile.ZipFile(archive) as source:
        source.extractall(folder / tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "tmp", help="Parent for a fresh, retained test directory")
    parser.add_argument("--model", type=Path, help="Local verified yolo11n.pt for full current-edition CPU runs")
    parser.add_argument("--scope", choices=("all", "legacy", "current"), default="all")
    parser.add_argument("--candidate", type=Path, default=REPO, help="Source tree or unpacked candidate wheel")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if not (candidate / "smartrain/services/learn/workspace.py").is_file() or not __debug__:
        parser.error("Use a candidate package tree and a Python interpreter with assertions enabled")
    sys.path.insert(0, str(candidate))
    args.out.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="u", dir=args.out.resolve()))
    print(base, flush=True)
    for key, value in environment(base, candidate).items():
        if os.environ.get(key) != value:
            os.environ[key] = value
    start = time.monotonic()
    results = []
    def record(result):
        results.append(result)
        print(result["tag"], result["case"], result["mastered"], flush=True)
        write(base / "matrix.json", {"seconds": time.monotonic() - start, "results": results})

    for tag in ("0.0.13", "0.0.14", "0.0.15", "0.0.16"):
        if args.scope == "current" and tag == "0.0.13" or args.scope == "legacy" and tag > "0.0.14":
            continue
        folder = base / tag[-2:]
        folder.mkdir()
        root = folder / "work"
        os.environ["SMART_TRAIN_LEARN_ROOT"] = str(root)
        if tag in {"0.0.15", "0.0.16"}:
            extract(folder, tag)
            for case in ("empty", "partial", "missing", "reset"):
                record(current(root, tag, case))
            if args.model:
                record(current(root, tag, "full", model=args.model.resolve()))
            else:
                print(tag, "full CPU profile requires --model", flush=True)
            continue
        for package in sorted({tag, "0.0.14"}):
            extract(folder, package)
        run_tag(root, tag, "seed")
        if args.scope != "current":
            for via14 in ((False, True) if tag == "0.0.13" else (False,)):
                for case in ("empty", "partial", "full", "changed", "lost", "reset"):
                    record(exercise(root, tag, via14, case))
        if tag == "0.0.14" and args.scope != "legacy":
            for package in ("0.0.15", "0.0.16"):
                extract(folder, package)
            record(current(root, tag, "chain"))


if __name__ == "__main__":
    main()
