"""CPU pilot acceptance, invoked by the installed Python outside the checkout."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import runpy
import shutil
import time
from pathlib import Path

import yaml

from smartrain.services.learn.jobs import JobManager, LearningWorkspace, RunSession

FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/learn_pilot_solutions.py"))
APPLIED = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/learn_applied_solutions.py"))
EDITS = {
    "ult_01_dataset": ("", "1 0.7422 0.6133 0.1719 0.1953\n"),
    "ult_02_train": ("default=64", "default=96"),
    "ult_03_val": ("default=64", "default=96"),
    "ult_04_predict": ("default=0.25", "default=0.01"),
    "ult_05_export": ("default=64", "default=96"),
    "st_01_workspace": ("REPLACE_ME", ("raw_data", "datasets", "runs")),
    "st_02_scan": ('DATASET_NAME = "learn_demo"', 'DATASET_NAME = "learn_transfer"'),
    "st_03_merge": ('CLASSES = "helmet,vest"', 'CLASSES = "vest"'),
    "st_04_train_cli": ("default=64", "default=96"),
    "st_05_analyze": ("train_best_metrics/", "train_last_metrics/"),
    "st_06_test_registry": ("PROMOTE_TO_REGISTRY = False", "PROMOTE_TO_REGISTRY = True"),
    "lab_01_prep": ('STRATEGY = "copy"', 'STRATEGY = "oversample"'),
    "lab_02_knobs": ("SIZE_B = 96", "SIZE_B = 128"),
}


def transfer_target(uid, unit):
    if uid == "ult_01_dataset":
        return "dataset/test/labels/test_8.txt"
    if uid == "st_01_workspace":
        return "README.md"
    return unit["project"]["run"]["target"]


def transfer_solution(uid, source):
    old, new = EDITS[uid]
    if uid == "ult_01_dataset":
        if any(line.split()[:1] == ["1"] for line in source.splitlines()):
            raise ValueError("The starter already contains a vest annotation")
        return source.rstrip() + "\n" + new
    replacements = new if isinstance(new, tuple) else (new,)
    if source.count(old) != len(replacements):
        raise ValueError(f"{uid}: expected {len(replacements)} edit targets for {old!r}")
    for replacement in replacements:
        source = source.replace(old, replacement, 1)
    return source


def run(manager, uid, kind, output, *, reject=False, **options):
    start = time.monotonic()
    job = manager.start(kind, uid, "operator", device="cpu", **options)
    while job["state"] in ("running", "queued"):
        if time.monotonic() - start > 1800:
            manager.cancel(job["job_id"])
            raise RuntimeError(f"Timed out: {uid}, {kind}")
        time.sleep(0.35)
        job = manager.get(job["job_id"])
    path = output / f"{uid}-{kind}-{job['phase']}-{job['job_id'][:8]}.json"
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path.name, job["state"], round(time.monotonic()-start, 1), job.get("detail", ""), flush=True)
    result = job.get("result") or {}
    if reject:
        expected = "practice" if uid in APPLIED["IDS"] else "transfer"
        if (job["phase"] != expected or job["state"] != "failed" or result.get("ok") is not False
                or result.get("status") != 1 or result.get("stale") or result.get("skipped")
                or not job.get("detail") or (expected == "transfer" and result.get("exit_code") != 0)):
            raise RuntimeError(f"{uid}: expected a grading refusal, got {job['state']} "
                               f"(exit={result.get('exit_code')}): {job.get('detail')}")
        return job
    if (job["state"] != "passed" or result.get("exit_code") not in (0, None)
            or (kind == "check" and not result.get("ok"))):
        raise RuntimeError(str(job.get("log"))[-900:])
    return job


def report(folder, full):
    with (full/"runs/detect/capstone/results.csv").open(encoding="utf-8-sig") as stream:
        value = list(csv.DictReader(stream))[-1]["metrics/mAP50(B)"]
    args = yaml.safe_load((full/"runs/detect/capstone/args.yaml").read_text(encoding="utf-8"))
    counts = [len(list((full/"dataset"/part/"images").glob("*.jpg"))) for part in ("train", "val", "test")]
    assert all(counts)
    notes = iter(["Детекция касок и жилетов для разметчика. Сравнить mAP50 на фиксированных кадрах.",
                  f"Использованы {counts[0]} train, {counts[1]} val и {counts[2]} test, синтетика с разметкой helmet и vest.",
                  f"Модель YOLO11n, imgsz={args['imgsz']}, epochs={args['epochs']}, batch={args['batch']}, "
                  f"device={args['device']}, начальные веса learn.pt.",
                  f"Веса runs/detect/capstone/weights/best.pt, mAP50 на последней эпохе составила {value} на val.",
                  "Освещение реальной стройки неизвестно. Нужна оценка на размеченных ночных кадрах."])
    path = folder / "README.md"
    text = path.read_text(encoding="utf-8")
    if "[Опишите" not in text and "epochs: null" not in text:
        return  # Keep a completed report on a targeted retry.
    for field, expected, actual in (("imgsz", 64, args["imgsz"]), ("epochs", "null", args["epochs"]),
                                    ("value", "null", value)):
        marker = f"{field}: {expected}"
        assert text.count(marker) == 1, marker
        text = text.replace(marker, f"{field}: {actual}")
    text, count = re.subn(r"(?m)^\[.*\]$", lambda _: next(notes), text)
    assert count == 5
    path.write_text(text, encoding="utf-8")


def project(w, manager, output):
    uid = "project_capstone"
    folder = w.create_project(uid)
    script = folder / "train_capstone.py"
    if "import" not in script.read_text(encoding="utf-8"):
        with script.open("a", encoding="utf-8") as stream:
            stream.write(FIXTURES["PROJECT_SOLUTION"])
    full = w.unit_view(uid)["project_runs"].get("full")
    if not full or not full["complete"]:
        run(manager, uid, "run", output, project_mode="full")
        full = w.unit_view(uid)["project_runs"]["full"]
    if not w.unit_view(uid)["project_runs"].get("analyze"):
        run(manager, uid, "run", output, project_mode="analyze", source_job_id=full["job_id"])
    modes = w.unit_view(uid)["project_runs"]
    assert modes["full"]["sha256"] == modes["analyze"]["sha256"]
    root = w.state_dir / "results"
    for mode, record in modes.items():
        events = json.loads((root / record["directory"] / "calls.json").read_bytes())
        assert {"val", "predict"} <= events.keys()
        assert ("train" in events) == (mode == "full") and set(events.values()) == {full["sha256"]}
    report(folder, root / full["directory"] / "p")
    run(manager, uid, "check", output)
    assert w.unit_view(uid)["mastered"] and w.unit_view(uid)["project_runs"] == modes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("units", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    # Restrict fixture writes to a new test directory or a previous run of this script.
    marker = args.root / ".pilot-fixtures"
    if args.root.exists() and not marker.exists() and any(args.root.iterdir()):
        raise ValueError("Choose a fresh pilot directory")
    args.root.mkdir(parents=True, exist_ok=True)
    marker.touch()
    w = LearningWorkspace(args.root)
    if os.environ.get("LEARN_PILOT_MODEL"):
        from smartrain.core.training.managed_model_resolver import learn_model_cache_dir, verified_cached_model
        models = learn_model_cache_dir(w.root)
        models.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.environ["LEARN_PILOT_MODEL"], models / "yolo11n.pt")
        if not verified_cached_model("yolo11n.pt", w.root):
            raise ValueError("Invalid pilot weights")
    manager = JobManager(w, RunSession())
    failures = []
    for uid in args.units or list(w.units):
        try:
            if uid in APPLIED["IDS"]:
                APPLIED["practice"](w, manager, uid, args.out, run)
                continue
            if w.units[uid]["project"]["interaction"] == "quiz":
                w.create_project(uid)
                questions = w.checks[w.units[uid]["task"]]["questions"]
                correct = {q["id"]: q["correct"] for q in questions}
                first = questions[0]
                wrong = {**correct, first["id"]: next(o["id"] for o in first["options"]
                                                        if o["id"] != first["correct"])}
                negative = w.run_check(unit_id=uid, answers=wrong)
                assert not negative["ok"] and not negative["diagnostics"][0]["correct"]
                assert negative["diagnostics"][0]["hint"]
                positive = w.run_check(unit_id=uid, answers=correct)
                assert positive["ok"] and len(positive["diagnostics"]) == 6 and w.unit_view(uid)["mastered"]
                (args.out / f"{uid}-quiz.json").write_text(json.dumps([negative, positive], ensure_ascii=False),
                                                           encoding="utf-8")
                continue
            if uid == "project_capstone":
                project(w, manager, args.out)
                continue
            folder = w.create_project(uid)
            if uid in FIXTURES["SOLUTIONS"]:
                (folder/"solution.py").write_text(FIXTURES["SOLUTIONS"][uid], encoding="utf-8")
            if uid == "ult_01_dataset":
                path = folder / "dataset/data.yaml"
                path.write_text(path.read_text(encoding="utf-8").replace("REPLACE_ME", ".")
                                .replace("broken/images", "val/images"), encoding="utf-8")
            if uid == "st_05_analyze" and not (folder/"analytics/comparison_runs.json").exists():
                run(manager, uid, "run", args.out)
            if w.unit_view(uid)["phase"] == "practice":
                run(manager, uid, "check", args.out)
            assert w.unit_view(uid)["phase"] == "transfer"
            if not w.unit_view(uid)["mastered"]:
                run(manager, uid, "check", args.out, reject=True)
                assert not w.unit_view(uid)["mastered"]
                target = folder / transfer_target(uid, w.get_unit(uid))
                source = target.read_text(encoding="utf-8")
                target.write_text(transfer_solution(uid, source), encoding="utf-8")
            run(manager, uid, "check", args.out)
            assert w.unit_view(uid)["mastered"]
        except Exception:
            import traceback
            traceback.print_exc()
            failures.append(uid)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
