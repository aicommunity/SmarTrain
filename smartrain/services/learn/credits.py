"""Per-attempt evidence. Read 0.0.13 snapshots without executing old projects."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from .diagnostics import failure, issue
from .practice import probe_result
from .practice_data import read, real_cases
from .safe_paths import has_link_component, is_link_or_junction

LEGACY = {"ult_02_train": (6, 5), "ult_03_val": (7, 5), "ult_04_predict": (8, 6),
          "st_02_scan": (5, 2), "st_05_analyze": (6, 5), "lab_01_prep": (3, 2), "lab_02_knobs": (7, 5)}
PROJECT = "project_capstone"
PHASES = ("practice", "transfer")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 512), b""):
            h.update(chunk)
    return h.hexdigest()


def active(data, key):
    ident = data.get("active_attempts", {}).get(key)
    return next((a for a in data.get("attempts", {}).get(key, []) if a["id"] == ident), {})


def required_items(unit):
    if unit["id"] == PROJECT:
        return ("project",)
    if unit["id"] in LEGACY:
        return (*PHASES, "code")
    return PHASES if unit.get("transfer_task") else ("practice",)


def requirements(unit, data, key, checks, fingerprint, practice_inputs=None):
    attempt = active(data, key)
    if unit["project"]["interaction"] != "code":
        return {}
    stored = data.get("requirements", {}).get(attempt.get("id"), {})
    earned = {}
    required = required_items(unit)
    for item in required:
        entry = stored.get(item, {})
        task = unit.get("transfer_task") if item == "transfer" else unit["task"]
        version = 1 if item == "code" else checks[task].get("version", 1)
        if (not entry.get("job_id") or entry.get("version") != version
                or entry.get("unit_version") != unit.get("version", 1)):
            continue
        if entry.get("source") != "0.0.13" and entry.get("source_attempt") != attempt.get("id"):
            continue
        if item in PHASES and unit["id"] in LEGACY:
            # The separately verified code receipt binds the current solution.
            pass
        elif item == "practice" and required == PHASES:
            if entry.get("practice_inputs") != practice_inputs:
                continue
        elif entry.get("fingerprint") != fingerprint:
            continue
        earned[item] = entry
    missing = [k for k in required if k not in earned]
    return {"earned": earned, "missing": missing, "programming": unit["id"] in LEGACY,
            "upgrade": bool(attempt and unit["id"] in (*LEGACY, PROJECT)
                            and attempt.get("unit_version", 0) < unit["version"]),
            "code_only": unit["id"] in LEGACY and all(earned.get(p, {}).get("source") == "0.0.13" for p in PHASES)}


def award(data, unit, attempt_id, receipt, code_only, practice_inputs=None):
    evidence = data.setdefault("requirements", {}).setdefault(attempt_id, {})
    base = dict(source="current", unit_version=unit.get("version", 1), job_id=receipt["result_id"],
                source_attempt=attempt_id, fingerprint=receipt["input_fingerprint"], date=receipt["verified_at"])
    if unit["id"] == PROJECT:
        evidence["project"] = dict(base, version=receipt["check_version"])
        return
    if not code_only:
        if practice_inputs is not None and receipt["phase"] == "practice":
            base["practice_inputs"] = practice_inputs
        evidence[receipt["phase"]] = dict(base, version=receipt["check_version"])
    if unit["id"] in LEGACY:
        evidence["code"] = dict(base, version=1)


def _file(root, rel):
    path = root / rel
    if (not rel or Path(rel).is_absolute() or ":" in rel or ".." in Path(rel).parts
            or not path.is_file() or has_link_component(root, path) or is_link_or_junction(path)):
        raise ValueError(f"Недоступен файл {rel}")
    return path


def verify_snapshot(folder, unit, job):
    root = folder / "p"
    if is_link_or_junction(root):
        raise ValueError("Недопустимый каталог результата")
    report = read(root, "learn-result.json")
    for field in ("job_id", "track", "unit_id", "attempt_id", "check_version", "task_id", "phase"):
        if job[field] != report[field]:
            raise ValueError(f"Не совпадает {field}")
    if (report["exercise_version"] != job["unit_version"]
            or report["inputs"]["source_fingerprint"] != job["input_fingerprint"]):
        raise ValueError("Версия или отпечаток исходников изменились")
    for state in (job, report["observations"]):
        if not state["ok"] or state["status"] != 0 or state["skipped"] or state["stale"] or state["exit_code"] != 0:
            raise ValueError("Проверка не завершилась успешно")
    hashes = {a["path"]: a["sha256"] for a in report["artifacts"]}
    for rel, expected in hashes.items():
        if digest(_file(root, rel)) != expected:
            raise ValueError(f"Изменён файл {rel}")
    phase = job["phase"]
    transfer = phase == "transfer"
    size = 96 if transfer else 64
    key = "learn_transfer" if transfer else "learn_demo"
    required = {
        "ult_02_train": ["runs/detect/learn_train/" + name for name in
                         ["args.yaml", "results.csv", "weights/best.pt", "training-source.json"]],
        "ult_03_val": ["runs/detect/learn_val/validation_report.json"],
        "ult_04_predict": ["runs/detect/learn_predict_comparison/prediction_report.json"],
        "st_02_scan": ["datasets/datasets_info.json", "datasets/datasets_scan_summary.json",
                       f"datasets/{key}/dataset_passport.json", f"raw_data/{key}/dataset_manifest.json"],
        "st_05_analyze": ["analytics/comparison_runs.json", "analytics/runs_summary.csv"]
                         + (["analysis_answer.json"] if transfer else []),
        "lab_01_prep": ["raw_data/prep_source/data.yaml", "datasets/prep_demo/data.yaml",
                        "datasets/prep_demo/balance_manifest.json"],
        "lab_02_knobs": ["runs/detect/knob_comparison.json"] + [
            f"runs/detect/knob_{name}/{file}" for name in ("a", "b")
            for file in ("args.yaml", "results.csv", "weights/best.pt", "training-source.json")],
    }[unit]
    for name in required:
        if name not in hashes:
            raise ValueError(f"Нет подтверждения {name}")
    if unit == "ult_02_train":
        if yaml.safe_load((root / required[0]).read_text(encoding="utf-8"))["imgsz"] != size:
            raise ValueError("Размер обучения не соответствует этапу")
    if unit in ("ult_03_val", "ult_04_predict"):
        info = read(root, required[0])
        if digest(_file(root, info["checkpoint"])) != info["checkpoint_sha256"]:
            raise ValueError("Были изменены веса")
        if unit == "ult_03_val" and info["imgsz"] != size:
            raise ValueError("Изменён размер оценки")
        if unit == "ult_04_predict":
            a, b = info["baseline"], info["selected"]
            if (a["conf"] != 0.25 or b["conf"] != (0.01 if transfer else 0.25)
                    or not a["frames"] or sorted(f["sha256"] for f in a["frames"]) !=
                    sorted(f["sha256"] for f in b["frames"])):
                raise ValueError("Не совпадают кадры или пороги")
    if unit == "st_05_analyze":
        pair = read(root, required[0])
        if set(pair) != {"imgsz_64", "imgsz_96"}:
            raise ValueError("Отсутствует пара 64/96")
        for run in pair.values():
            for rel in ("training_metadata.json", "train-ultralytics/args.yaml", "train-ultralytics/results.csv"):
                if f"{run}/{rel}" not in hashes:
                    raise ValueError(f"Нет подтверждения {rel}")
    if unit == "lab_01_prep":
        if read(root, required[-1])["strategy"] != ("oversample" if transfer else "copy"):
            raise ValueError("Стратегия не соответствует этапу")
    if unit == "lab_02_knobs":
        if [r["imgsz"] for r in read(root, required[0])["runs"]] != [64, 128 if transfer else 96]:
            raise ValueError("Несовместимые размеры")
    return list(real_cases(unit, root, phase, archived=True))


def review(workspace, unit, track, attempt_id, data, selected=None):
    uid = unit["id"]
    earned, reasons, cases = {}, {}, []
    if uid not in LEGACY:
        return {}, {}, []
    version, check = LEGACY[uid]
    results = workspace.state_dir / "results"
    for folder in sorted(results.glob("*"), key=lambda f: f.name):
        if not re.fullmatch(r"[a-f0-9]{8,32}", folder.name) or has_link_component(workspace.state_dir, folder):
            continue
        phase = None
        try:
            job = read(folder, "job.json")
            if (job["unit_id"], job["track"], job["attempt_id"]) != (uid, track, attempt_id):
                continue
            phase = job["phase"]
            if phase not in PHASES or phase in earned:
                continue
            job_id = job["job_id"]
            if selected and job_id != selected.get(phase, {}).get("job_id"):
                continue
            if (not re.fullmatch("[a-f0-9]{32}", job_id) or not job_id.startswith(folder.name)
                    or job["task_id"] != unit["task" if phase == "practice" else "transfer_task"]
                    or (job["unit_version"], job["check_version"]) != (version, check)):
                continue
            if data.get("reset_at"):
                meta = read(workspace.state_dir, f"jobs/{job_id}.json")
                if meta["created_at"] <= data["reset_at"] or meta["state"] != "passed" or meta["kind"] != "check":
                    continue
            samples = verify_snapshot(folder, uid, job)
            earned[phase] = dict(source="0.0.13", source_attempt=attempt_id, job_id=job_id,
                                 unit_version=unit["version"], version=workspace.checks[job["task_id"]]["version"],
                                 original_versions=[version, check], fingerprint=job["input_fingerprint"],
                                 date=(folder / "job.json").stat().st_mtime)
            cases.extend(samples)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, yaml.YAMLError) as exc:
            if phase in PHASES:
                reasons[phase] = str(exc)
    return earned, {p: reasons.get(p, "Нет совместимой сохранённой проверки") for p in PHASES if p not in earned}, cases


def check_code_only(workspace, unit, folder, track, credits, cancel):
    earned = credits["earned"]
    _, missing, samples = review(workspace, unit, track, earned["practice"]["source_attempt"],
                                 workspace.load_progress(), earned)
    if missing:
        return failure([issue("source", "Проверка кода", "Источник изменён.",
                              "Повторите проверку этапа, чтобы обновить сохранённые результаты.")],
                       unchecked=("Функции",))
    return probe_result(unit["id"], folder, extra=samples, cancel_event=cancel)
