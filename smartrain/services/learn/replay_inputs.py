"""Rebuild a lesson in a new directory, without modifying an attempt or executing archived code."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from smartrain.services.datasets.dataset_hash import calculate_dataset_hash

from .credits import digest
from .demo_dataset import GENERATOR_VERSION, _check_existing_profile
from .execution_profile import TRAINING_UNITS
from .safe_paths import has_link_component, is_link_or_junction
from .training_inputs import matches_run, prepare_dataset
from .workspace import LearningError, LearningWorkspace, _copy_starter

_DATASET = "ult_01_dataset"
_CHECKPOINTS = {"ult_03_val", "ult_04_predict", "ult_05_export"}
_ANALYZE = "st_05_analyze"
_REGISTRY = "st_06_test_registry"
_RUN_INDEX = {_ANALYZE: "analytics/comparison_runs.json", _REGISTRY: "tested_run.json"}
_SELECTED = "inputs/replay_runs.json"
_BEST = "runs/detect/learn_train/weights/best.pt"
_CHECKPOINT = "inputs/checkpoint.pt"
_RECEIPT = "inputs/checkpoint.json"
_GUARD = ".replay-inputs.json"
_REPORTS = {
    "ult_03_val": "runs/detect/learn_val/validation_report.json",
    "ult_04_predict": "runs/detect/learn_predict_comparison/prediction_report.json",
    "ult_05_export": "runs/detect/learn_export/parity_report.json",
}


def _dataset(ident: str) -> str | None:
    if ident.startswith("ult_") or ident == "lab_02_knobs":
        return "dataset"
    if ident in {"st_03_merge", "st_04_train_cli", _ANALYZE, _REGISTRY}:
        return "raw_data/learn_demo"
    return None


def _training_files(run: Path):
    """Only these training products and their identity record travel with a selected SmarTrain run."""
    for folder, dirs, names in os.walk(run, followlinks=False):
        base = Path(folder)
        dirs[:] = [name for name in dirs if name != "tests" and not is_link_or_junction(base / name)]
        for name in names:
            if name in {"args.yaml", "results.csv", "learn-input.json", "training_metadata.json"} or name.endswith(".pt"):
                yield base / name


def snapshot_manifest(folder: Path, unit: dict[str, Any]) -> dict[str, str]:
    """Record replay inputs after checks. Dataset manifests already carry the per-frame hashes."""
    if not unit.get("transfer_task"):
        return {}
    ident = unit["id"]
    project = unit["project"]
    names = set(project["editable_files"]) | set(project.get("support_files", []))
    dataset = _dataset(ident)
    if dataset:
        names.update((f"{dataset}/data.yaml", f"{dataset}/dataset_manifest.json"))
    if ident in _CHECKPOINTS:
        names.update((_CHECKPOINT, _RECEIPT, _BEST))
    if ident in _RUN_INDEX:
        names.update((_RUN_INDEX[ident], _SELECTED))
        runs = folder / "runs/learn_demo"
        if not has_link_component(folder, runs):
            names.update(path.relative_to(folder).as_posix() for path in _training_files(runs))
    return {rel: digest(folder / rel) for rel in sorted(names)
            if not has_link_component(folder, folder / rel) and (folder / rel).is_file()}


def _require(ok: object, reason: str) -> None:
    if not ok:
        raise LearningError(reason, code="replay_input", status=409)


def _file(folder: Path, name: str) -> Path:
    path = folder / name
    _require(name and not Path(name).is_absolute() and ".." not in Path(name).parts and ":" not in name
             and "\\" not in name and not has_link_component(folder, path), "Недопустимый путь или ссылка в результате.")
    _require(path.is_file(), f"Нет сохранённого файла {name}.")
    return path


def _read(folder: Path, name: str) -> dict[str, Any]:
    data = json.loads(_file(folder, name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(name)
    return data


@dataclass
class _Snapshot:
    folder: Path
    job: dict[str, Any]
    hashes: dict[str, str]
    legacy: bool

    def checked(self, name: str, expected: str | None = None) -> Path:
        path = _file(self.folder, name)
        actual = digest(path)
        if expected is not None:
            _require(actual == expected, f"Изменён файл {name}.")
        if not self.legacy or name in self.hashes:
            _require(self.hashes.get(name) == actual, f"Нет подтверждения файла {name} или он изменён.")
        return path


def _snapshot(ws: LearningWorkspace, unit: dict[str, Any], track: str, attempt_id: str,
              phase: str, entry: dict[str, Any]) -> _Snapshot:
    task = unit["task" if phase == "practice" else "transfer_task"]
    versions = [unit["version"], ws.checks[task]["version"]]
    _require([entry.get("unit_version"), entry.get("version")] == versions
             and entry.get("original_versions", versions) == versions,
             "В старой версии другие исходники. Повторите первое задание в копии.")
    expected_attempt = attempt_id
    root = ws.root
    if entry.get("source") == "replay":
        _require(phase == "practice" and isinstance(entry.get("source_root"), Path),
                 "Нужна подтверждённая копия первого задания.")
        root = entry["source_root"]
        expected_attempt = entry["source_attempt"]
        _require(root != ws.root and ".." not in root.parts and not has_link_component(ws.root, root),
                 "Копия не принадлежит этому учебному каталогу.")
    jid = entry.get("job_id", "")
    _require(entry.get("source_attempt") == expected_attempt and re.fullmatch("[a-f0-9]{32}", jid),
             "Подтверждение относится к другой попытке.")
    # Check jobs started in the CLI also have a results directory but no browser job index.
    folder, job = saved_result(root, jid)
    report = _read(folder, "learn-result.json")
    identity = dict(track=track, unit_id=unit["id"], attempt_id=expected_attempt, phase=phase,
                    task_id=task, check_version=versions[1], job_id=jid)
    _require(all(job.get(k) == report.get(k) == value for k, value in identity.items())
             and job.get("unit_version") == report.get("exercise_version") == versions[0],
             "Результат не соответствует заданию, попытке или версии проверки.")
    for status in (job, report["observations"]):
        _require(status["ok"] is True and status["status"] == status["exit_code"] == 0
                 and not status["skipped"] and not status["stale"], "Нужен успешный результат этого этапа.")
    inputs = report["inputs"]
    _require(job["input_fingerprint"] == inputs["source_fingerprint"] == entry["fingerprint"],
             "Сохранённый результат относится к другим исходникам.")
    hashes = {item["path"]: item["sha256"] for item in report["artifacts"]}
    replay_files = inputs.get("replay_files")
    if replay_files is not None:
        _require(isinstance(replay_files, dict), "Повреждён перечень сохранённых файлов.")
        for rel, sha in replay_files.items():
            _require(hashes.setdefault(rel, sha) == sha, f"Не совпадают сведения о файле {rel}.")
    for name, sha in hashes.items():
        _require(digest(_file(folder, name)) == sha, f"Изменён файл {name}.")
    return _Snapshot(folder, job, hashes, replay_files is None)


def _old_sources_match(ws: LearningWorkspace, unit: dict[str, Any], snap: _Snapshot) -> bool:
    # In 0.0.16 the pre-run fingerprint could precede generation of the dataset, runs and caches.
    # Only accept a byte-for-byte match, never obtain a missing solution from the active editor.
    patterns = unit["project"].get("input_patterns", [])
    for inputs in (patterns, [name for name in patterns if name.startswith("inputs/")]):
        project = dict(unit["project"], input_patterns=inputs)
        if ws._source_fingerprint(snap.folder, dict(unit, project=project)) == snap.job["input_fingerprint"]:
            return True
    return False


@dataclass
class _Plan:
    job_id: str | None = None
    profile: str | None = None
    files: dict[str, Path] = field(default_factory=dict)
    checkpoint: dict[str, Any] | None = None
    selected: dict[str, str] = field(default_factory=dict)


def _dataset_files(folder: Path, dataset: str, profile: str, *, editable_label: str | None = None):
    """Derive allowed paths from the lesson profile, never from untrusted manifest paths."""
    manifest = f"{dataset}/dataset_manifest.json"
    data = _read(folder, manifest)
    _require(data["generator_version"] == GENERATOR_VERSION and data["class_names"] == ["helmet", "vest"],
             "Несовместимая версия набора или порядок классов.")
    _check_existing_profile(folder / dataset, profile)
    frames = {row["scene_id"]: row for row in data["files"]}
    _require(len(frames) == len(data["files"]) == sum(data["split_counts"].values()),
             "Состав набора изменился.")
    for split in ("train", "val", "test"):
        for i in range(data["split_counts"][split]):
            row = frames[f"{split}-{i:04d}"]
            for kind, ext in (("image", "jpg"), ("label", "txt")):
                rel = f"{split}/{kind}s/{split}_{i}.{ext}"
                name = f"{dataset}/{rel}"
                path = _file(folder, name)
                _require(row[kind] == rel and (editable_label == name or digest(path) == row[kind + "_sha256"]),
                         f"Данные изменились. Проверьте {name}.")
                yield name, path
    for name in (manifest, f"{dataset}/data.yaml"):
        yield name, _file(folder, name)


def _weights(plan: _Plan, snap: _Snapshot, ident: str) -> None:
    report_name = _REPORTS[ident]
    _require(report_name in snap.hashes, "В результате нет подтверждённого отчёта о весах.")
    report = _read(snap.folder, report_name)
    is_export = ident == "ult_05_export"
    sha = report["weights_sha256" if is_export else "checkpoint_sha256"]
    selected = (snap.folder / _RECEIPT).is_file()
    rel = _CHECKPOINT if selected else _BEST
    _require(is_export or report["checkpoint"] == rel, "Изменился источник весов.")
    _require((snap.folder / rel).is_file(), "Нет прежних весов. Сначала повторите первое задание в копии.")
    plan.files[_CHECKPOINT] = snap.checked(rel, sha)
    if selected:
        info = _read(snap.folder, _RECEIPT)
        _require(info["generator_version"] == GENERATOR_VERSION and info["sha256"] == sha
                 and re.fullmatch("[a-f0-9]{32}", info["job_id"]) and info["attempt_id"],
                 "Данные о выбранных весах изменились.")
        plan.files[_RECEIPT] = snap.checked(_RECEIPT)
    else:
        # Pin even a model originally trained by the check. The starter would otherwise train again.
        plan.checkpoint = dict(job_id=snap.job["job_id"], attempt_id=snap.job["attempt_id"],
                               sha256=sha, generator_version=GENERATOR_VERSION)


def require_selected_runs(folder: Path, selected: dict[int, Path]) -> None:
    """Run after the CLI scan, before any fallback training or selection of another run."""
    expected = _read(folder, _SELECTED)
    current = {str(size): path.relative_to(folder).as_posix() for size, path in selected.items()}
    if not expected or expected != current or os.environ.get("SMART_TRAIN_FORCE_RETRAIN") == "1":
        raise ValueError("Сохранённые запуски не подходят к данным или устройству. Обучение не начато. "
                         "Создайте копию заново или повторите первое задание с исходной заготовки.")


def _runs(plan: _Plan, snap: _Snapshot, ident: str) -> None:
    index = _RUN_INDEX[ident]
    _require(index in snap.hashes, "Список использованных запусков не подтверждён.")
    record = _read(snap.folder, index)
    if ident == _ANALYZE:
        _require(set(record) == {"imgsz_64", "imgsz_96"}, "Нет подтверждённой пары 64/96.")
        selected = {size: record[f"imgsz_{size}"] for size in (64, 96)}
        plan.files[index] = snap.checked(index)
    else:
        selected = {64: record["run_id"]}
    # prepare_dataset normalises the path in-place. A checked copy is already normalised.
    dataset = snap.folder / "raw_data/learn_demo"
    cfg = yaml.safe_load(_file(dataset, "data.yaml").read_text(encoding="utf-8"))
    _require(isinstance(cfg, dict) and "path" not in cfg, "Не подтверждён корень набора learn_demo.")
    dataset_id = prepare_dataset(dataset)
    dataset_hash = calculate_dataset_hash(dataset)
    for size, name in selected.items():
        _require(re.fullmatch(r"runs/learn_demo/[^/\\:]+", name) and Path(name).name not in {".", ".."},
                 "Не удалось определить сохранённый запуск learn_demo.")
        run = snap.folder / name
        meta = _read(snap.folder, name + "/training_metadata.json")
        proof = _file(snap.folder, name + "/learn-input.json")
        origin = meta["training_info"]["dataset"]
        _require(origin["name"] == "learn_demo" and origin["hash"] == dataset_hash
                 and meta["status"]["training"]["success"] is True and matches_run(run, dataset_id),
                 f"Изменились данные, веса или параметры запуска {size}. Подготовьте новый опыт.")
        if ident == _ANALYZE:
            pair = snap.job["analysis_pair"][f"imgsz_{size}"]
            _require(pair["run_id"] == name and pair["sha256"] == digest(proof),
                     "Снимок относится к другой паре запусков.")
        args = _file(run, "train-ultralytics/args.yaml")
        _require(yaml.safe_load(args.read_text(encoding="utf-8"))["imgsz"] == size,
                 f"Изменился размер входа запуска {size}.")
        _file(run, "train-ultralytics/results.csv")
        files = [p.relative_to(snap.folder).as_posix() for p in _training_files(run)]
        _require(any(rel.endswith(".pt") for rel in files), f"Нет весов запуска {size}.")
        for rel in files:
            plan.files[rel] = snap.checked(rel)
        plan.selected[str(size)] = name


def _plan(ws: LearningWorkspace, unit: dict[str, Any], track: str, attempt_id: str,
          phase: str, earned: dict[str, Any], mode: str) -> _Plan:
    ident = unit["id"]
    _require(unit.get("transfer_task") and phase in {"practice", "transfer"} and mode in {"starter", "solution"},
             "Для этого задания нет такого варианта повтора.")
    _require(earned.get(phase) and track in unit["tracks"], "Сначала выполните задание в основной попытке.")
    if mode == "starter" and (phase == "practice" or ident == "st_01_workspace"):
        return _Plan()
    source_phase = phase if mode == "solution" else "practice"
    _require(earned.get(source_phase), "Сначала повторите первое задание в копии.")
    snap = _snapshot(ws, unit, track, attempt_id, source_phase, earned[source_phase])
    plan = _Plan(job_id=snap.job["job_id"])
    if ident in TRAINING_UNITS:
        plan.profile = snap.job["execution_profile"]
        _require(plan.profile in {"cpu_train", "cuda"}, "Нужен совместимый профиль обучения.")
    project = unit["project"]
    # Only the student's editable files travel. Always install current support scripts.
    target = project.get("default_by_phase", {}).get("transfer", project["default_file"])
    edits = [rel for rel in project["editable_files"] if mode == "solution" or rel != target]
    if snap.legacy and not all(rel in snap.hashes for rel in edits):
        _require(_old_sources_match(ws, unit, snap),
                 "Невозможно подтвердить исходники старого решения. Решите задание заново в копии.")
    for rel in edits:
        plan.files[rel] = snap.checked(rel)
    dataset = _dataset(ident)
    if dataset:
        files = dict(_dataset_files(snap.folder, dataset, snap.job["execution_profile"],
                                    editable_label=target if ident == _DATASET else None))
        if ident != _DATASET:
            for rel in ("data.yaml", "dataset_manifest.json"):
                snap.checked(f"{dataset}/{rel}")
            plan.files.update(files)
    if ident in _CHECKPOINTS:
        _weights(plan, snap, ident)
    if ident in _RUN_INDEX:
        _runs(plan, snap, ident)
    return plan


_UNREADABLE = (OSError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError)


def saved_result(root: Path, jid: str) -> tuple[Path, dict]:
    """Resolve both CLI and HTTP checks by their complete ID, never by a stored absolute path."""
    from .result_layout import REPLAY_RESULTS_DIRNAME

    _require(isinstance(jid, str) and re.fullmatch("[a-f0-9]{32}", jid), "Папка результатов недоступна.")
    for results in (root / REPLAY_RESULTS_DIRNAME, root / ".smartrain-learn" / "results"):
        _require(not has_link_component(root, results), "Папка результатов недоступна.")
        if not results.is_dir():
            continue
        for n in (8, 12, 16, 32):
            parent = results / jid[:n]
            if has_link_component(results, parent / "p") or not (parent / "job.json").is_file():
                continue
            try:
                job = _read(parent, "job.json")
            except _UNREADABLE as exc:
                raise LearningError("Сохранённый результат повреждён.", status=409) from exc
            if job.get("job_id") == jid and (parent / "p").is_dir():
                return parent / "p", job
    raise LearningError("Сохранённый результат задания недоступен.", status=409)


def _reason(exc: Exception) -> str:
    if isinstance(exc, LearningError):
        return str(exc)
    if isinstance(exc, OSError):
        return f"Не удалось прочитать или записать файлы повтора. {exc.strerror or exc}"
    return "Повреждены сведения о результате или несовместим профиль данных. Повторите первое задание в копии."


def availability(ws: LearningWorkspace, unit: dict[str, Any], track: str, attempt_id: str,
                 phase: str, earned: dict[str, Any]) -> dict[str, str]:
    result = {}
    for mode in ("starter", "solution"):
        try:
            _plan(ws, unit, track, attempt_id, phase, earned, mode)
            result[mode] = ""
        except (LearningError, *_UNREADABLE) as exc:
            result[mode] = _reason(exc)
    return result


def _write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _dataset_config(root: Path) -> dict[str, Any]:
    path = _file(root, "data.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("data.yaml")
    location = data.pop("path", ".")
    _require((root / location).resolve() == root.resolve(), "В data.yaml изменён путь к данным повтора.")
    return data


def _training_metadata(folder: Path, run: str) -> dict[str, Any]:
    # Running test again updates the test results, while the origin of the weights must stay fixed.
    meta = _read(folder, run + "/training_metadata.json")
    return {"training": meta["status"]["training"], "training_info": meta["training_info"]}


def _install(plan: _Plan, unit: dict[str, Any], dest: Path) -> None:
    # dest is the caller's fresh staging path. Leave any previous copy in place until publication.
    _copy_starter(unit["starter"], dest)
    for rel, source in plan.files.items():
        target = dest / rel
        _require(not has_link_component(dest, target), f"Недопустимый путь {rel}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if plan.checkpoint is not None:
        _write(dest / _RECEIPT, plan.checkpoint)
    dataset = _dataset(unit["id"])
    config = None
    if dataset and unit["id"] != _DATASET and f"{dataset}/data.yaml" in plan.files:
        # A replay directory moves after preparation. Keep only portable paths inside its YAML.
        path = dest / dataset / "data.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if "path" in data:
            data.pop("path")
            path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        config = _dataset_config(dest / dataset)
    immutable = set(plan.files).difference(unit["project"]["editable_files"])
    if plan.checkpoint:
        immutable.add(_RECEIPT)
    if plan.selected:
        _write(dest / _SELECTED, plan.selected)
        immutable.add(_SELECTED)
    if dataset:
        # The starter may rebase data.yaml. Frame identities stay in the pinned dataset manifest.
        immutable = {rel for rel in immutable if not rel.startswith(dataset + "/") or rel.endswith("dataset_manifest.json")}
    training = {}
    if unit["id"] == _REGISTRY:
        # SmarTrain updates the test section in the training metadata on every new test.
        training = {run: _training_metadata(dest, run) for run in plan.selected.values()}
        immutable = {rel for rel in immutable if not rel.endswith("/training_metadata.json")}
    hashes = {rel: digest(_file(dest, rel)) for rel in sorted(immutable)}
    _write(dest / _GUARD, dict(unit_id=unit["id"], source_job_id=plan.job_id, profile=plan.profile,
                               files=hashes, config=config, training=training))


def prepare(ws: LearningWorkspace, unit: dict[str, Any], track: str, attempt_id: str, phase: str,
            earned: dict[str, Any], mode: str, dest: Path) -> None:
    _require(not dest.exists() and ".." not in dest.parts and not has_link_component(ws.root, dest),
             "Для повтора нужна новая папка внутри учебного каталога.")
    try:
        plan = _plan(ws, unit, track, attempt_id, phase, earned, mode)
        _install(plan, unit, dest)
    except _UNREADABLE as exc:
        raise LearningError(_reason(exc), code="replay_input", status=409) from exc


def verify_prepared(folder: Path, unit: dict[str, Any], profile_id: str) -> None:
    """Recheck pinned inputs before running a learner's copy, including after server restart."""
    try:
        record = _read(folder, _GUARD)
        ident = unit["id"]
        _require(record["unit_id"] == ident, "Учебная копия относится к другому уроку.")
        expected = record["profile"]
        _require(not expected or expected == profile_id,
                 f"Для сохранённых данных выберите прежний профиль {expected}.")
        for rel, sha in record["files"].items():
            _require(digest(_file(folder, rel)) == sha, f"Изменён вход повтора {rel}. Создайте копию заново.")
        dataset = _dataset(ident)
        if dataset and f"{dataset}/dataset_manifest.json" in record["files"]:
            _require(_dataset_config(folder / dataset) == record["config"], "Изменились настройки набора повтора.")
            for _ in _dataset_files(folder, dataset, profile_id):
                pass
        if ident in _RUN_INDEX and record["source_job_id"]:
            expected_runs = {Path(rel).parent.name for rel in record["files"] if rel.endswith("/learn-input.json")}
            root = folder / "runs/learn_demo"
            found = {run.name for run in root.iterdir() if run.is_dir()}
            _require(found == expected_runs, "Изменился выбор запусков. Создайте учебную копию заново.")
            for name, metadata in record["training"].items():
                _require(_training_metadata(folder, name) == metadata, "Изменились метаданные обучения.")
            for run in found:
                for path in _training_files(root / run):
                    rel = path.relative_to(folder).as_posix()
                    _require(rel in record["files"] or rel.removesuffix("/training_metadata.json") in record["training"],
                             f"Лишний файл запуска {rel}. Создайте учебную копию заново.")
    except _UNREADABLE as exc:
        raise LearningError(_reason(exc), code="replay_input", status=409) from exc
