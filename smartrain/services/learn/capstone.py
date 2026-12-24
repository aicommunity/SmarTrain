"""Bind project execution, analysis and README to the same attempt and model."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from . import credits
from .course_contracts import _validate_readme
from .execution_profile import starting_weights
from .model_validation import verify
from .practice import matches, summarize
from .practice_data import read
from .result_layout import new_result_dir
from .runner import copy_project, run_command

SCRIPT = "train_capstone.py"
RUN = "runs/detect/capstone"
WEIGHTS = RUN + "/weights/best.pt"
REPORT = "analysis.json"


def snapshots(data, attempt):
    return data.get("project_runs", {}).get(attempt, {})


def root_for(workspace, record):
    name = record["directory"]
    if not name or Path(name).name != name or not record["job_id"].startswith(name):
        raise ValueError("Некорректная запись запуска")
    root = workspace.state_dir / "results" / name / "p"
    if not root.is_dir() or credits.has_link_component(workspace.state_dir, root):
        raise ValueError("Папка запуска больше недоступна")
    return root


def source(workspace, attempt, source_id, data_hash):
    record = snapshots(workspace.load_progress(), attempt).get("full", {})
    if not source_id or source_id != record.get("job_id") or record.get("data") != data_hash:
        raise ValueError("Выберите полное обучение этой попытки с теми же данными.")
    path = credits._file(root_for(workspace, record), WEIGHTS)
    if credits.digest(path) != record["sha256"]:
        raise ValueError("Изменены сохранённые веса. Выполните полный запуск.")
    return path


def prediction_example(root):
    """Match one rendered prediction to a test frame, excluding train/val plots."""
    from PIL import Image

    names = {path.stem for path in (root / "dataset/test/images").iterdir() if path.is_file()}
    for path in sorted((root / "runs").rglob("*")):
        if path.stem not in names or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        rel = path.relative_to(root).as_posix()
        with Image.open(credits._file(root, rel)) as image:
            image.verify()
        return rel
    return None


def execute(workspace, job, cancel, callback):
    from .checking import _rebase_project_paths
    unit = workspace.get_unit(credits.PROJECT)
    folder = Path(job["project_path"])
    attempt = job["attempt_id"]
    mode = job["project_mode"]
    profile = job["execution_profile"]
    directory = new_result_dir(workspace.state_dir / "results", job["job_id"])
    root = copy_project(folder, directory, project_dirname="p",
                        include_patterns=[SCRIPT, *unit["project"]["input_patterns"]])
    _rebase_project_paths(folder, root)
    initial = Path(starting_weights(profile)).resolve()
    if not initial.is_file():
        raise ValueError("Сначала подготовьте стартовую модель")
    target = root / WEIGHTS
    before = None
    if mode == "analyze":
        original = source(workspace, attempt, job["source_job_id"], job["data_fingerprint"])
        target = root / "inputs/best.pt"
        target.parent.mkdir()
        shutil.copyfile(original, target)
        before = credits.digest(original)
    params = {"LEARN_MODE": mode, "LEARN_DEVICE": job["device"], "LEARN_START": str(initial),
              "LEARN_CHECKPOINT": str(target.relative_to(root)), "LEARN_EPOCHS": str(profile["epochs"]),
              "LEARN_BATCH": str(profile.get("batch", 1)), "LEARN_SEED": str(profile.get("seed", 0)),
              "SMART_TRAIN_LEARN_ROOT": str(workspace.root), "SMART_TRAIN_LEARN_PROFILE": profile["id"],
              "SMART_TRAIN_LEARN_DEVICE": job["device"], "SMART_TRAIN_FORCE_RETRAIN": "1"}
    result = run_command([sys.executable, "-m", "smartrain.services.learn.project_worker"],
                         cwd=root, env_extra=params, timeout_sec=1800, cancel_event=cancel, output_callback=callback)
    result["result_path"] = str(root)
    if cancel.is_set() or result.get("timeout"):
        return result
    events = read(directory, "calls.json") if (directory / "calls.json").is_file() else {}
    if not target.is_file() or (mode == "full" and "train" not in events):
        result.update(ok=False, detail=result.get("stderr", "")[-750:] or "Нет обученных весов")
        return result
    sha = credits.digest(credits._file(root, target.relative_to(root).as_posix()))
    if (mode == "analyze" and (sha != before or (root / WEIGHTS).exists() or "train" in events)
            or any(value != sha for value in events.values())):
        raise ValueError("Изменилась модель между обучением и анализом")
    if mode == "full":
        ok, reason = verify("checkpoint", root, {"weights": str(target)}, {"cancel_event": cancel})
        if not ok:
            raise ValueError(reason)
    ok = bool(result["ok"] and "val" in events and "predict" in events and (root / REPORT).is_file())
    preview = None
    if ok:
        try:
            preview = prediction_example(root)
        except (ValueError, OSError):
            pass
        if not preview:
            ok = False
            result["stderr"] = "Сохраните предсказания test в runs с именами кадров. Для predict укажите save=True."
    record = dict(job_id=job["job_id"], directory=directory.name, sha256=sha, data=job["data_fingerprint"],
                  code=credits.digest(root / SCRIPT), complete=ok, mode=mode, device=job["device"],
                  profile=profile, source_job_id=job.get("source_job_id"), files={})
    for rel in ([REPORT] if ok else []) + ([RUN+"/args.yaml", RUN+"/results.csv"] if mode == "full" else []):
        record["files"][rel] = credits.digest(credits._file(root, rel))
    if preview:
        record["example"] = {"path": preview, "sha256": credits.digest(credits._file(root, preview))}
    with workspace.lock:
        data = workspace.load_progress()
        if (cancel.is_set() or workspace._source_fingerprint(folder, unit) != job["input_fingerprint"]
                or attempt != data["active_attempts"].get(f"{job['track']}:{credits.PROJECT}")):
            raise ValueError("Программа или данные изменились. Запустите сохранённую редакцию.")
        entries = data.setdefault("project_runs", {}).setdefault(attempt, {})
        if mode == "full":
            entries.clear()
        if ok or mode == "full":
            entries[mode] = record
        workspace.save_progress(data)
    detail = ("Полный запуск завершён. Проверьте режим отладки." if mode == "full" else
              "Отладка завершена. Можно проверить задание.") if ok else (
                  "Проверьте анализ и файл analysis.json. " + result.get("stderr", "")[-550:])
    result.update(ok=ok, detail=detail, checkpoint_sha256=sha)
    return result


def validate_analysis(params):
    """Independent val and test, always called in the model validation process."""
    import torch
    from ultralytics import YOLO

    from .exercise_support import detection_summary
    from .model_validation import check_metrics

    torch.set_num_threads(2)
    model = YOLO(params["weights"])
    with tempfile.TemporaryDirectory() as temp:
        result = model.val(data=params["data"], split="val", imgsz=64, device=params["device"],
                           project=temp, name="validation", plots=False, verbose=False)
        metrics, rows = detection_summary(result, model.names)
        predictions = model.predict(source=str(Path(params["data"]).parent / "test/images"),
                                    device=params["device"], conf=0.25, iou=0.7, imgsz=64, batch=1,
                                    verbose=False, save=False)
    frames = {Path(r.path).name: [int(x) for x in r.boxes.cls.tolist()] for r in predictions}
    summary = summarize(frames)
    for path in params["reports"]:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        check_metrics(report, metrics, rows)
        if not matches(report["summary"], summary) or not matches(
                report["frames"], {key: summarize({key: ids})["classes"] for key, ids in frames.items()}):
            raise ValueError("Проверьте рамки по кадрам и классам на test")
    return {"metrics": metrics, "summary": summary, "sha256": credits.digest(Path(params["weights"]))}


def grade(workspace, folder, attempt, directory, check, cancel, callback):
    from .checking import _evaluate_static, _rebase_project_paths
    unit = workspace.get_unit(credits.PROJECT)
    entries = snapshots(workspace.load_progress(), attempt)
    full, debug = entries.get("full"), entries.get("analyze")
    code = credits.digest(folder / SCRIPT)
    data = workspace._data_fingerprint(folder, unit)
    for mode, record in [("полный запуск", full), ("отладку", debug)]:
        if not record or not record["complete"] or record["code"] != code or record["data"] != data:
            raise ValueError(f"Выполните {mode} с текущим кодом и данными.")
    if (debug["source_job_id"] != full["job_id"] or debug["sha256"] != full["sha256"]
            or debug["device"] != full["device"]):
        raise ValueError("Оба режима должны использовать одну модель и устройство.")
    source(workspace, attempt, full["job_id"], data)
    root = copy_project(folder, directory, project_dirname="p",
                        include_patterns=[SCRIPT, "README.md", *unit["project"]["input_patterns"]])
    _rebase_project_paths(folder, root)
    for record in (full, debug):
        old = root_for(workspace, record)
        for rel, sha in record["files"].items():
            file = credits._file(old, rel)
            if credits.digest(file) != sha:
                raise ValueError(f"Изменён файл результата {rel}")
            new = root / (rel if record is full else "debug.json")
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, new)
        example = record.get("example")
        if not example or credits.digest(credits._file(old, example["path"])) != example["sha256"]:
            raise ValueError("Нет подтверждённого изображения test. Повторите соответствующий режим с save=True.")
        report = read(old, REPORT)
        expected = WEIGHTS if record is full else "inputs/best.pt"
        if (Path(report["checkpoint"]).as_posix() != expected or report["val_split"] != "val"
                or report["predict_split"] != "test" or report["imgsz"] != 64 or report["conf"] != 0.25):
            raise ValueError("В analysis.json проверьте checkpoint, val, test, imgsz и conf.")
    (root / WEIGHTS).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source(workspace, attempt, full["job_id"], data), root / WEIGHTS)
    context = dict(learn_execution=dict(full["profile"], device=full["device"]), cancel_event=cancel, output_callback=callback)
    ok, detail = _validate_readme(root, check)
    if not ok:
        raise ValueError(detail)
    for condition in check["conditions"]:
        ok, detail = _evaluate_static(condition, root, context)
        if not ok:
            raise ValueError(detail)
    ok, detail = verify("project", root, dict(weights=str(root / WEIGHTS), data=str(root / "dataset/data.yaml"),
                       device=full["device"], reports=[str(root / REPORT), str(root / "debug.json")]), context)
    if not ok:
        raise ValueError(detail)
    return dict(ok=True, status=0, kind="project", exit_code=0, workdir=str(root),
                independent_validations=context["independent_validations"],
                project_sources={r["mode"]: {key: r[key] for key in ("job_id", "sha256", "code", "data", "example")}
                                 for r in (full, debug)},
                detail="Оба режима, веса и отчёт согласованы.", device=full["device"],
                execution_profile=full["profile"]["id"])
