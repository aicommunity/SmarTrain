"""CPU pilot acceptance, invoked by the installed Python outside the checkout."""
from __future__ import annotations

import argparse
import csv
import json
import re
import runpy
import time
from pathlib import Path

from smartrain.services.learn.jobs import JobManager, LearningWorkspace, RunSession

FIXTURES = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/learn_pilot_solutions.py"))
EDITS = {
    "ult_02_train": ("default=64", "default=96"),
    "ult_03_val": ("default=64", "default=96"),
    "ult_04_predict": ("default=0.25", "default=0.01"),
    "st_02_scan": ('DATASET_NAME = "learn_demo"', 'DATASET_NAME = "learn_transfer"'),
    "st_05_analyze": ("train_best_metrics/", "train_last_metrics/"),
    "lab_01_prep": ('STRATEGY = "copy"', 'STRATEGY = "oversample"'),
    "lab_02_knobs": ("SIZE_B = 96", "SIZE_B = 128"),
}


def run(manager, uid, kind, output, **options):
    start = time.monotonic()
    job = manager.start(kind, uid, "operator", device="cpu", **options)
    while job["state"] in ("running", "queued"):
        time.sleep(0.35)
        job = manager.get(job["job_id"])
    path = output / f"{uid}-{kind}-{job['phase']}-{job['job_id'][:8]}.json"
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path.name, job["state"], round(time.monotonic()-start, 1), job.get("detail", ""), flush=True)
    if job["state"] != "passed":
        raise RuntimeError(str(job.get("log"))[-900:])
    return job


def report(folder, full):
    with (full/"runs/detect/capstone/results.csv").open(encoding="utf-8-sig") as stream:
        value = list(csv.DictReader(stream))[-1]["metrics/mAP50(B)"]
    notes = iter(["Детекция касок и жилетов для разметчика. Сравнить mAP50 на фиксированных кадрах.",
                  "Использованы 24 train, 12 val и 12 test, синтетика с разметкой helmet и vest в формате YOLO.",
                  "Модель YOLO11n, 64 пикселя, 3 эпохи на CPU, размер батча 4, начальные веса learn.pt.",
                  f"Веса runs/detect/capstone/weights/best.pt, mAP50 на последней эпохе составила {value} на val.",
                  "Освещение реальной стройки неизвестно. Нужна оценка на размеченных ночных кадрах."])
    path = folder / "README.md"
    text = path.read_text(encoding="utf-8").replace("epochs: null", "epochs: 3").replace("value: null", "value: "+value)
    path.write_text(re.sub(r"(?m)^\[.*\]$", lambda _: next(notes), text), encoding="utf-8")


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
    manager = JobManager(w, RunSession())
    failures = []
    for uid in args.units or [*EDITS, "project_capstone"]:
        try:
            if uid == "project_capstone":
                project(w, manager, args.out)
                continue
            folder = w.create_project(uid)
            (folder/"solution.py").write_text(FIXTURES["SOLUTIONS"][uid], encoding="utf-8")
            if uid == "st_05_analyze" and not (folder/"analytics/comparison_runs.json").exists():
                run(manager, uid, "run", args.out)
            if w.unit_view(uid)["phase"] == "practice":
                run(manager, uid, "check", args.out)
            assert w.unit_view(uid)["phase"] == "transfer"
            target = folder / w.get_unit(uid)["project"]["run"]["target"]
            old, new = EDITS[uid]
            source = target.read_text(encoding="utf-8")
            assert old in source or new in source
            target.write_text(source.replace(old, new), encoding="utf-8")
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
