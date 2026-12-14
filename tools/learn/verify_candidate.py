"""One local CPU acceptance pass, with explicit receipts and no remote execution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import yaml

from smartrain.core.training.managed_model_resolver import PINNED_MODELS
from smartrain.services.learn.catalog import load_catalog, load_checks
from smartrain.services.learn.checking import _evaluate_static
from smartrain.services.learn.jobs import JobManager
from smartrain.services.learn.run_session import RunSession
from smartrain.services.learn.runner import copy_project, run_command
from smartrain.services.learn.workspace import LearningWorkspace


def edit(workspace, unit_id, relative, transform):
    code = workspace.read_code(unit_id, "operator", relative)
    workspace.save_code(unit_id, transform(code["content"]), code["sha256"], "operator", relative)


def run_job(manager, kind, unit_id, output):
    started = manager.start(kind, unit_id, "operator", device="cpu")
    deadline = time.monotonic() + 1800
    while True:
        job = manager.get(started["job_id"])
        if job["state"] not in {"queued", "running"}:
            break
        if time.monotonic() > deadline:
            manager.cancel(job["job_id"])
            raise RuntimeError(f"acceptance timeout: {unit_id}")
        time.sleep(0.25)
    (output / f"{unit_id}-{kind}-{job['job_id'][:8]}.json").write_text(
        json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print(unit_id, kind, job["state"], job.get("detail", ""), flush=True)
    if job["state"] != "passed":
        raise RuntimeError(f"{unit_id}: {job.get('detail')}; log: {job.get('log', '')[-2000:]}")
    return job


def capstone_readme(root):
    csv_path = root / "runs/detect/capstone/results.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        last = list(csv.DictReader(stream))[-1]
    metric = "metrics/mAP50(B)"
    value = float(last[metric])
    sections = {
        "Цель проекта": "Проверить воспроизводимый процесс обнаружения защитной экипировки. Пользователь результата — учащийся курса. Критерий этого эксперимента — согласованность параметров, модели и отчёта.",
        "Данные и разметка": "Синтетический набор генератора v3 содержит классы helmet и vest. В коротком профиле используются 12 train, 12 val и 12 test кадров с прямоугольными рамками YOLO. Реальные фотографии здесь не проверялись.",
        "Параметры обучения": "Использована базовая модель yolo11n.pt, размер входа 64, одна эпоха, batch 1, устройство CPU. Запуск сохраняет args.yaml и результаты обучения для последующей сверки.",
        "Результаты": f"Checkpoint сохранён в runs/detect/capstone/weights/best.pt. Последняя строка results.csv содержит {metric}={value}. Это метрика последней эпохи обучения, а не отдельная оценка best.pt.",
        "Ограничения": "Короткий запуск на синтетических кадрах не доказывает пригодность модели для производства. Следующий проверяемый шаг — собрать независимые реальные кадры и отдельно измерить ошибки на них.",
    }
    text = "# Итоговый учебный эксперимент\n\n" + "\n\n".join(f"## {name}\n\n{body}" for name, body in sections.items())
    experiment = {"experiment": {"run": "runs/detect/capstone", "imgsz": 64, "epochs": 1,
                   "weights": "runs/detect/capstone/weights/best.pt",
                   "metric": {"name": metric, "source": "runs/detect/capstone/results.csv:last", "value": value}}}
    return text + "\n\n```yaml\n" + yaml.safe_dump(experiment, allow_unicode=True) + "```\n"


def transfer_edit(workspace, unit_id, root):
    edits = {
        "ult_02_train": ("train.py", "default=64", "default=96"),
        "ult_03_val": ("val.py", "default=64", "default=96"),
        "ult_04_predict": ("predict.py", "default=0.25", "default=0.01"),
        "ult_05_export": ("export.py", "default=64", "default=96"),
        "st_02_scan": ("setup_and_scan.py", 'DATASET_NAME = "learn_demo"', 'DATASET_NAME = "learn_transfer"'),
        "st_03_merge": ("setup_and_merge.py", 'CLASSES = "helmet,vest"', 'CLASSES = "vest"'),
        "st_04_train_cli": ("setup_and_train.py", "default=64", "default=96"),
        "st_06_test_registry": ("setup_and_test.py", "PROMOTE_TO_REGISTRY = False", "PROMOTE_TO_REGISTRY = True"),
        "lab_01_prep": ("prep.py", 'STRATEGY = "copy"', 'STRATEGY = "oversample"'),
        "lab_02_knobs": ("compare_knobs.py", "SIZE_B = 96", "SIZE_B = 128"),
    }
    if unit_id in edits:
        relative, old, new = edits[unit_id]
        edit(workspace, unit_id, relative, lambda content: content.replace(old, new))
    elif unit_id == "ult_01_dataset":
        edit(workspace, unit_id, "dataset/test/labels/test_8.txt", lambda content: content + "1 0.7421875 0.61328125 0.171875 0.1953125\n")
    elif unit_id == "st_01_workspace":
        edit(workspace, unit_id, "README.md", lambda content: content.replace("source: REPLACE_ME", "source: raw_data")
             .replace("working_data: REPLACE_ME", "working_data: datasets").replace("results: REPLACE_ME", "results: runs"))
    elif unit_id == "st_05_analyze":
        mapping = json.loads((root / "analytics/comparison_runs.json").read_text())
        choices = []
        for size in (64, 96):
            results = next((root / mapping[f"imgsz_{size}"]).glob("train*/results.csv"))
            with results.open(encoding="utf-8-sig", newline="") as stream:
                value = max(float(row["metrics/mAP50-95(B)"]) for row in csv.DictReader(stream))
            choices.append((value, size))
        value, size = max(choices)
        answer = {"selected_run": mapping[f"imgsz_{size}"], "imgsz": size,
                  "metric_name": "train_best_metrics/mAP50-95(B)", "metric_value": value,
                  "metric_source": "analytics/runs_summary.csv:train_best_metrics/mAP50-95(B)"}
        edit(workspace, unit_id, "analysis_answer.json", lambda _: json.dumps(answer))
    else:
        raise ValueError(f"no explicit transfer solution for {unit_id}")


def contract_refuses(check, project, report):
    conditions = check.get("conditions") or [check]
    try:
        return any(not _evaluate_static(condition, project, report)[0] for condition in conditions)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return True  # Missing or malformed evidence is a refusal, never a successful grade.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--experiment", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ.update(SMART_TRAIN_LEARN_ROOT=str(args.root.resolve()), SMART_TRAIN_LEARN_DEVICE="cpu",
                      SMART_TRAIN_FORCE_NON_INTERACTIVE="1", YOLO_AUTOINSTALL="False")
    model = args.model.resolve()
    if hashlib.sha256(model.read_bytes()).hexdigest() != PINNED_MODELS["yolo11n.pt"]["sha256"]:
        raise ValueError("base checkpoint SHA-256 mismatch")
    cache = args.root / ".smartrain-learn/assets/models"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, cache / "yolo11n.pt")
    workspace = LearningWorkspace(args.root)
    manager = JobManager(workspace, RunSession())
    _, units = load_catalog()
    checks = load_checks()
    results = []
    for unit_id, unit in units.items():
        if unit["project"]["interaction"] != "code" or args.only and unit_id not in args.only:
            continue
        root = workspace.create_project(unit_id, "operator")
        try:
            if unit_id == "ult_01_dataset":
                edit(workspace, unit_id, "dataset/data.yaml", lambda content: content.replace("path: REPLACE_ME", "path: .").replace("val: broken/images", "val: val/images"))
            if unit_id in {"st_05_analyze", "project_capstone"}:
                run_job(manager, "run", unit_id, args.out)
            if unit_id == "project_capstone":
                edit(workspace, unit_id, "README.md", lambda _: capstone_readme(root))
            practice = run_job(manager, "check", unit_id, args.out)
            record = {"unit_id": unit_id, "practice": True}
            if unit.get("transfer_task"):
                project = Path(practice["result"]["result_path"])
                context = {"stdout": practice.get("log", ""), "learn_execution": {
                    **practice["execution_profile"], "device": "cpu", "profile_version": 1}}
                check = checks[unit["transfer_task"]]
                assert contract_refuses(check, project, context), "untouched practice passed transfer"
                source = next(project.glob("*.py"), project / "README.md")
                before = source.read_bytes()
                try:
                    source.write_bytes(before + b"\n# harmless acceptance comment\n")
                    assert contract_refuses(check, project, context), "comment-only edit passed transfer"
                finally:
                    source.write_bytes(before)
                scratch = args.root / ".scratch" / uuid.uuid4().hex[:8]
                manifest = unit["project"]
                copied = copy_project(root, scratch, project_dirname="p", clean_paths=manifest.get("check_clean_paths", []),
                                      include_patterns=[*manifest.get("editable_files", []), *manifest.get("support_files", []),
                                                        *manifest.get("input_patterns", [])])
                empty = run_command([sys.executable, "-c", "pass"], cwd=copied, timeout_sec=10)
                assert empty["ok"] and contract_refuses(check, copied, {"stdout": ""}), "old outputs passed without execution"
                shutil.rmtree(scratch)
                transfer_edit(workspace, unit_id, root)
                transfer = run_job(manager, "check", unit_id, args.out)
                record.update(transfer=True, negative_contracts=["unchanged_practice", "comment_only", "old_outputs_noop"],
                              result_id=transfer["job_id"])
            results.append(record)
        except Exception as exc:
            results.append({"unit_id": unit_id, "error": f"{type(exc).__name__}: {exc}"})
            print(unit_id, "ERROR", str(exc), flush=True)
        (args.out / "cpu-matrix.json").write_text(json.dumps({"root": str(args.root), "results": results,
            "negative_scope": "contracts on actual practice artifacts; no repeated ML training for negative cases"},
            ensure_ascii=False, indent=2), encoding="utf-8")
    if args.experiment and not any("error" in result for result in results):
        experiment = run_job(manager, "experiment", "ult_02_train", args.out)
        (args.out / "cpu-experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
