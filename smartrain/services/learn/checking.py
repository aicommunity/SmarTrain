"""Declarative learn checks."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from threading import Event
from typing import Any, Callable

import yaml

from smartrain.services.learn.catalog import load_checks
from smartrain.services.learn.device_policy import resolve_learn_device, should_skip_cuda_check
from smartrain.services.learn.execution_profile import (
    PROFILE_ENV,
    profile_id_for_device,
    resolve_execution_profile,
)
from smartrain.services.learn.execution_profile import execution_profile as get_execution_profile
from smartrain.services.learn.runner import cleanup_dir, copy_project, run_command, run_python_script
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction

# exit semantics: 0 ok, 1 fail, 2 error, 3 timeout, 4 skipped
STATUS_OK = 0
STATUS_FAIL = 1
STATUS_ERROR = 2
STATUS_TIMEOUT = 3
STATUS_SKIPPED = 4


def _glob_exists(root: Path, pattern: str) -> bool:
    return bool(_glob_paths(root, pattern))


def _glob_paths(root: Path, pattern: str) -> list[Path]:
    direct = root / pattern
    candidates = [direct] if direct.exists() else root.glob(pattern)
    return [path for path in candidates
            if not is_link_or_junction(path) and not has_link_component(root, path)]


def _safe_project_file(root: Path, relative: str) -> Path:
    path = root / relative
    resolved_root = root.resolve()
    resolved = path.resolve(strict=False)
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"project file escapes the project: {relative}")
    if has_link_component(root, path):
        raise ValueError(f"project file crosses a symbolic link or junction: {relative}")
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_path_get(data: Any, dotted: str) -> Any:
    cur = data
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, dict) and part.lstrip("-").isdigit() and int(part) in cur:
            cur = cur[int(part)]  # YAML maps such as names: {0: helmet}
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(dotted)
    return cur


def _dataset_valid(root: Path, dataset_rel: str) -> tuple[bool, str]:
    ds = root / dataset_rel
    if not ds.is_dir():
        return False, f"dataset missing: {dataset_rel}"
    yaml_path = ds / "data.yaml"
    if not yaml_path.is_file():
        return False, "data.yaml missing"
    pairs = 0
    for split in ("train", "val", "test"):
        images = ds / split / "images"
        labels = ds / split / "labels"
        if not images.is_dir() or not labels.is_dir():
            continue
        for img in list(images.glob("*.jpg")) + list(images.glob("*.png")):
            label = labels / (img.stem + ".txt")
            if label.is_file():
                pairs += 1
    if pairs <= 0:
        return False, "no image/label pairs"
    return True, f"pairs={pairs}"


def _dataset_config_valid(project: Path, check: dict[str, Any]) -> tuple[bool, str]:
    rel = str(check.get("path") or "dataset/data.yaml")
    yaml_path = project / rel
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False, "data.yaml must contain a mapping"
    configured_root = data.get("path")
    if "path" not in data:
        # Ultralytics permits data.yaml without an explicit ``path``; in that
        # case split paths are relative to the YAML file itself.
        dataset_root = yaml_path.parent.resolve()
    else:
        if not isinstance(configured_root, str) or not configured_root.strip() or configured_root == "REPLACE_ME":
            return False, "data.yaml path is empty or not configured"
        root_value = Path(configured_root)
        dataset_root = root_value.resolve() if root_value.is_absolute() else (yaml_path.parent / root_value).resolve()
    if dataset_root != project.resolve() and project.resolve() not in dataset_root.parents:
        return False, "data.yaml path points outside the checked project"
    names = data.get("names")
    if not isinstance(names, list) or not names or len(set(map(str, names))) != len(names):
        return False, "names must be a non-empty list of unique class names"
    if data.get("nc") != len(names):
        return False, f"nc={data.get('nc')!r} does not match {len(names)} class names"
    expected_names = check.get("expected_names")
    if expected_names is not None and names != expected_names:
        return False, f"names must equal {expected_names!r}, got {names!r}"
    pairs = 0
    for split in check.get("required_splits") or ["train", "val", "test"]:
        value = data.get(split)
        if split == "val" and not value:
            value = data.get("valid")
        if not isinstance(value, str) or not value.strip():
            return False, f"missing path for split {split}"
        images = (dataset_root / value).resolve()
        if images != project.resolve() and project.resolve() not in images.parents:
            return False, f"split {split} points outside the checked project"
        labels = images.parent / "labels"
        if not images.is_dir() or not labels.is_dir():
            return False, f"split {split} needs images and labels folders"
        image_files = [*images.glob("*.jpg"), *images.glob("*.jpeg"), *images.glob("*.png"), *images.glob("*.webp")]
        if not image_files:
            return False, f"split {split} contains no images"
        for image in image_files:
            label = labels / f"{image.stem}.txt"
            if not label.is_file():
                return False, f"label missing for {image.name}"
            for line in label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    return False, f"invalid YOLO label row in {label.name}"
                try:
                    class_id = int(fields[0])
                    coords = [float(value) for value in fields[1:]]
                except ValueError:
                    return False, f"non-numeric YOLO label row in {label.name}"
                if not 0 <= class_id < len(names) or any(not 0 <= value <= 1 for value in coords):
                    return False, f"label values are out of range in {label.name}"
            pairs += 1
    return True, f"valid dataset: {len(names)} classes, {pairs} image/label pairs"


def _analysis_comparison_contract(check: dict[str, Any], project: Path) -> tuple[bool, str]:
    answer_rel = str(check.get("answer") or "analysis_answer.json")
    report_rel = str(check.get("report") or "analytics/runs_summary.csv")
    index_rel = str(check.get("index") or "analytics/comparison_runs.json")
    metric_name = "train_best_metrics/mAP50-95(B)"
    metric_source = f"{report_rel}:{metric_name}"
    report_path = _safe_project_file(project, report_rel)
    index_path = _safe_project_file(project, index_rel)
    try:
        comparison = _read_json(index_path)
        if not isinstance(comparison, dict):
            return False, f"{index_rel} должен содержать объект с ID двух запусков"
        with report_path.open(encoding="utf-8-sig", newline="") as stream:
            report_rows = list(csv.DictReader(stream))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        return False, f"Не удалось прочитать таблицу analyze или список запусков: {exc}"
    if not report_rows:
        return False, f"{report_rel} не содержит строк запусков"

    runs_by_size: dict[int, dict[str, Any]] = {}
    for image_size in (64, 96):
        run_rel = comparison.get(f"imgsz_{image_size}")
        if not isinstance(run_rel, str) or not run_rel:
            return False, f"{index_rel}: отсутствует ID запуска imgsz_{image_size}"
        run_dir = _safe_project_file(project, run_rel)
        metadata_path = _safe_project_file(project, f"{run_rel}/training_metadata.json")
        if not metadata_path.is_file():
            return False, f"Не найден metadata запуска {run_rel}"
        try:
            metadata = _read_json(metadata_path)
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"{metadata_path.relative_to(project).as_posix()}: ошибка чтения JSON: {exc}"
        if not isinstance(metadata, dict):
            return False, f"{run_rel}/training_metadata.json должен содержать JSON-объект"
        status = metadata.get("status") or {}
        training_status = status.get("training") if isinstance(status, dict) else {}
        if not isinstance(training_status, dict) or training_status.get("success") is not True:
            return False, f"{run_rel}: обучение не отмечено успешным"
        training_info = metadata.get("training_info")
        training_info = training_info if isinstance(training_info, dict) else {}
        dataset = training_info.get("dataset")
        dataset = dataset if isinstance(dataset, dict) else {}
        hyperparameters = training_info.get("hyperparameters")
        hyperparameters = hyperparameters if isinstance(hyperparameters, dict) else {}
        summary = training_info.get("ultralytics_train")
        summary = summary if isinstance(summary, dict) else {}
        if dataset.get("name") != "learn_demo":
            return False, f"{run_rel}: запуск должен использовать набор learn_demo"
        if hyperparameters.get("image_size") != image_size:
            return False, f"{run_rel}: metadata image_size={hyperparameters.get('image_size')!r}; ожидается {image_size}"
        if summary.get("imgsz") != image_size:
            return False, f"{run_rel}: Ultralytics imgsz={summary.get('imgsz')!r}; ожидается {image_size}"

        args_paths = [
            path for path in run_dir.rglob("args.yaml")
            if path.is_file() and "tests" not in path.relative_to(run_dir).parts
        ]
        args_match = None
        for args_path in args_paths:
            try:
                args_data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if args_data.get("imgsz") == image_size:
                args_match = args_path
                break
        if args_match is None:
            return False, f"{run_rel}: args.yaml не подтверждает imgsz={image_size}"

        result_paths = [
            path for path in run_dir.rglob("results.csv")
            if path.is_file() and path.parent.name.startswith("train")
            and "tests" not in path.relative_to(run_dir).parts
        ]
        raw_metric = None
        for results_path in result_paths:
            try:
                with results_path.open(encoding="utf-8-sig", newline="") as stream:
                    result_rows = list(csv.DictReader(stream))
            except (OSError, csv.Error):
                continue
            values = []
            for row in result_rows:
                try:
                    value = float(row.get("metrics/mAP50-95(B)", ""))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and 0 <= value <= 1:
                    values.append(value)
            if values:
                raw_metric = max(values)
                break
        if raw_metric is None:
            return False, f"{run_rel}: results.csv не содержит конечной метрики mAP50-95(B)"
        if not any(path.is_file() and path.suffix.casefold() == ".pt"
                   for path in run_dir.rglob("*.pt") if "tests" not in path.relative_to(run_dir).parts):
            return False, f"{run_rel}: отсутствуют веса обученного запуска"

        matching_rows = []
        for row in report_rows:
            raw_run = row.get("run_dir")
            if not raw_run:
                continue
            row_path = Path(raw_run)
            if not row_path.is_absolute():
                row_path = project / row_path
            try:
                row_rel = row_path.resolve().relative_to(project.resolve()).as_posix()
            except ValueError:
                continue
            if row_rel == run_dir.resolve().relative_to(project.resolve()).as_posix():
                matching_rows.append(row)
        if len(matching_rows) != 1:
            return False, f"{report_rel}: для запуска {run_rel} найдено строк: {len(matching_rows)}"
        row = matching_rows[0]
        if row.get("dataset_name") != "learn_demo" or str(row.get("training_ok", "")).casefold() != "true":
            return False, f"{report_rel}: строка {run_rel} не подтверждает успешное обучение на learn_demo"
        if row.get("dataset_hash") != dataset.get("hash"):
            return False, f"{report_rel}: hash набора для {run_rel} не совпадает с metadata"
        if str(row.get("train_image_size", "")).strip() != str(image_size):
            return False, f"{report_rel}: train_image_size для {run_rel} не равен {image_size}"
        try:
            report_metric = float(row.get(metric_name, ""))
        except (TypeError, ValueError):
            return False, f"{report_rel}: в строке {run_rel} отсутствует числовой {metric_name}"
        if (not math.isfinite(report_metric) or not 0 <= report_metric <= 1
                or not math.isclose(report_metric, raw_metric, rel_tol=0.0, abs_tol=1e-6)):
            return False, (f"{report_rel}: {metric_name} для {run_rel} не совпадает с результатами обучения "
                           f"({report_metric!r} против {raw_metric:g})")
        runs_by_size[image_size] = {
            "run_id": run_dir.resolve().relative_to(project.resolve()).as_posix(),
            "metric": report_metric,
            "dataset_hash": dataset.get("hash"),
        }

    if not runs_by_size[64].get("dataset_hash") or (
            runs_by_size[64]["dataset_hash"] != runs_by_size[96]["dataset_hash"]):
        return False, "Запуски 64/96 должны использовать одну версию набора learn_demo"
    if not check.get("require_answer", False):
        return True, "В таблице есть два свежих запуска learn_demo: imgsz=64 и imgsz=96; метрики сверены с results.csv"

    answer_path = _safe_project_file(project, answer_rel)
    try:
        answer = _read_json(answer_path)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Не удалось прочитать {answer_rel}: {exc}"
    if not isinstance(answer, dict):
        return False, f"{answer_rel} должен содержать объект с выбранным запуском и метрикой"
    selected_run = answer.get("selected_run")
    selected = next((size for size, data in runs_by_size.items() if data["run_id"] == selected_run), None)
    if selected is None:
        return False, f"В {answer_rel} выберите run_id из analytics/comparison_runs.json"
    if answer.get("imgsz") != selected:
        return False, f"В {answer_rel} imgsz должен совпадать с выбранным запуском ({selected})"
    if answer.get("metric_name") != metric_name:
        return False, f"В {answer_rel} выберите метрику {metric_name}"
    if answer.get("metric_source") != metric_source:
        return False, f"В {answer_rel} укажите источник {metric_source}"
    try:
        answer_metric = float(answer.get("metric_value"))
    except (TypeError, ValueError):
        return False, f"В {answer_rel} metric_value должен быть числом из таблицы"
    expected_metric = runs_by_size[selected]["metric"]
    if not math.isfinite(answer_metric) or not math.isclose(answer_metric, expected_metric, rel_tol=0.0, abs_tol=1e-6):
        return False, f"В {answer_rel} metric_value не совпадает со строкой выбранного run ({expected_metric:g})"
    if answer_metric < max(data["metric"] for data in runs_by_size.values()) - 1e-6:
        return False, "Выберите запуск с максимальным train_best_metrics/mAP50-95(B); при равенстве допустим любой"
    return True, f"Выбран {selected_run}: imgsz={selected}, {metric_name}={answer_metric:g}; источник сверён"


def _tested_run_contract(project: Path) -> tuple[bool, str, str | None, Path | None, dict[str, Any] | None, Path | None, Path | None]:
    try:
        selection = _read_json(_safe_project_file(project, "tested_run.json"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Не удалось прочитать tested_run.json: {exc}", None, None, None, None, None
    if not isinstance(selection, dict) or not isinstance(selection.get("run_id"), str):
        return False, "tested_run.json должен указывать на run, переданный команде test", None, None, None, None, None
    run_rel = selection["run_id"]
    run_dir = _safe_project_file(project, run_rel)
    metadata_path = _safe_project_file(project, f"{run_rel}/training_metadata.json")
    if not run_dir.is_dir() or not metadata_path.is_file():
        return False, f"Не найден протестированный run {run_rel}", run_rel, run_dir, None, None, None
    try:
        metadata = _read_json(metadata_path)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"{run_rel}/training_metadata.json: {exc}", run_rel, run_dir, None, None, None
    if not isinstance(metadata, dict):
        return False, f"{run_rel}/training_metadata.json должен содержать JSON-объект", run_rel, run_dir, None, None, None
    status = metadata.get("status")
    training = status.get("training") if isinstance(status, dict) else {}
    if not isinstance(training, dict) or training.get("success") is not True:
        return False, f"{run_rel}: обучение не завершилось успешно", run_rel, run_dir, metadata, None, None

    paths = metadata.get("paths")
    best_name = paths.get("best_model") if isinstance(paths, dict) else None
    weight_candidates = []
    if isinstance(best_name, str) and best_name:
        best_path = Path(best_name)
        if not best_path.is_absolute():
            weight_candidates.extend([
                _safe_project_file(run_dir, best_name),
                _safe_project_file(run_dir, f"models/{best_path.name}"),
                _safe_project_file(run_dir, f"train-ultralytics/weights/{best_path.name}"),
            ])
    weight_candidates.extend(
        path for path in run_dir.rglob("*.pt")
        if path.is_file() and "tests" not in path.relative_to(run_dir).parts
    )
    checkpoint = next((path for path in weight_candidates if path.is_file()), None)
    if checkpoint is None:
        return False, f"{run_rel}: не найдены веса выбранного run", run_rel, run_dir, metadata, None, None

    formats = metadata.get("test_artifacts_by_format")
    pt_record = formats.get("pt") if isinstance(formats, dict) else None
    records = pt_record.get("artifacts") if isinstance(pt_record, dict) else None
    candidates = [item for item in records if isinstance(item, dict)] if isinstance(records, list) else []
    if isinstance(pt_record, dict):
        candidates.insert(0, pt_record)
    checkpoint_rel = checkpoint.relative_to(run_dir).as_posix()
    matching = [item for item in candidates if str(item.get("target_path") or "").replace("\\", "/") == checkpoint_rel]
    record = next((item for item in matching if item.get("status") == "ok"), None)
    if record is None:
        return False, f"{run_rel}: test для checkpoint {checkpoint_rel} не подтверждён в artifacts manifest", run_rel, run_dir, metadata, checkpoint, None
    metrics_rel = record.get("metrics_csv")
    if not isinstance(metrics_rel, str) or not metrics_rel:
        return False, f"{run_rel}: manifest test не указывает metrics_csv", run_rel, run_dir, metadata, checkpoint, None
    metrics_path = _safe_project_file(run_dir, metrics_rel)
    if not metrics_path.is_file():
        return False, f"{run_rel}: отсутствует test metrics {metrics_rel}", run_rel, run_dir, metadata, checkpoint, metrics_path
    try:
        with metrics_path.open(encoding="utf-8-sig", newline="") as stream:
            metric_rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        return False, f"{run_rel}: не удалось прочитать test metrics: {exc}", run_rel, run_dir, metadata, checkpoint, metrics_path
    if not metric_rows:
        return False, f"{run_rel}: test metrics CSV пуст", run_rel, run_dir, metadata, checkpoint, metrics_path
    return True, f"test metrics подтверждены для checkpoint {checkpoint_rel}", run_rel, run_dir, metadata, checkpoint, metrics_path


def _registry_promotion_contract(check: dict[str, Any], project: Path) -> tuple[bool, str]:
    script_rel = str(check.get("script") or "setup_and_test.py")
    script_path = _safe_project_file(project, script_rel)
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)
    except (OSError, SyntaxError) as exc:
        return False, f"Не удалось проверить переключатель PROMOTE_TO_REGISTRY в {script_rel}: {exc}"
    promotion_enabled = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "PROMOTE_TO_REGISTRY" for target in node.targets):
            try:
                promotion_enabled = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                promotion_enabled = None
    if promotion_enabled is not True:
        return False, f"В {script_rel} включите PROMOTE_TO_REGISTRY = True"

    tested_ok, tested_detail, tested_run_id, tested_run_dir, tested_metadata, tested_weights, tested_metrics = (
        _tested_run_contract(project)
    )
    if not tested_ok:
        return False, tested_detail

    selection_rel = str(check.get("selection") or "registry_selection.json")
    try:
        selection = _read_json(_safe_project_file(project, selection_rel))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Не удалось прочитать {selection_rel}: {exc}"
    if not isinstance(selection, dict):
        return False, f"{selection_rel} должен содержать ID run и manifest модели"
    run_rel = selection.get("run_id")
    manifest_rel = selection.get("model_manifest")
    if not isinstance(run_rel, str) or not isinstance(manifest_rel, str):
        return False, f"{selection_rel} не содержит run_id/model_manifest"
    if run_rel != tested_run_id:
        return False, f"Registry выбран для {run_rel}, а test выполнен для {tested_run_id}"
    run_dir = _safe_project_file(project, run_rel)
    manifest_path = _safe_project_file(project, manifest_rel)
    if not run_dir.is_dir() or not manifest_path.is_file():
        return False, f"Не найден run или манифест реестра для {run_rel}"
    try:
        source_metadata = _read_json(_safe_project_file(project, f"{run_rel}/training_metadata.json"))
        registry_manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Ошибка чтения metadata/manifest: {exc}"
    if not isinstance(source_metadata, dict) or not isinstance(registry_manifest, dict):
        return False, "training_metadata.json и model_manifest.json должны быть JSON-объектами"
    source_status = source_metadata.get("status") or {}
    source_training = source_status.get("training") if isinstance(source_status, dict) else {}
    if not isinstance(source_training, dict) or source_training.get("success") is not True:
        return False, f"{run_rel}: исходный run не завершил обучение успешно"
    if (registry_manifest.get("source_run_relative") or registry_manifest.get("source_run")) != run_rel:
        return False, f"{manifest_rel}: source_run не указывает на выбранный run {run_rel}"

    weights_rel = registry_manifest.get("weights_file")
    if not isinstance(weights_rel, str) or not weights_rel:
        return False, f"{manifest_rel}: отсутствует weights_file"
    promoted_weights = _safe_project_file(manifest_path.parent, weights_rel)
    if not promoted_weights.is_file():
        return False, f"В registry отсутствуют веса {weights_rel}"
    source_candidates = [_safe_project_file(run_dir, weights_rel)]
    source_paths = source_metadata.get("paths")
    best_name = source_paths.get("best_model") if isinstance(source_paths, dict) else None
    if isinstance(best_name, str) and best_name:
        best_path = Path(best_name)
        if not best_path.is_absolute():
            source_candidates.extend([
                _safe_project_file(run_dir, best_name),
                _safe_project_file(run_dir, f"models/{best_path.name}"),
                _safe_project_file(run_dir, f"train-ultralytics/weights/{best_path.name}"),
            ])
    source_weight = next((path for path in source_candidates if path.is_file()), None)
    if source_weight is None:
        return False, f"{run_rel}: не найдены веса, соответствующие weights_file={weights_rel}"
    if tested_weights is None or _file_sha256(source_weight) != _file_sha256(tested_weights):
        return False, "Registry продвинул checkpoint, который не проходил выбранный test"
    if _file_sha256(source_weight) != _file_sha256(promoted_weights):
        return False, f"Хеш весов registry не совпадает с исходным run {run_rel}"

    registry_meta_rel = f"{manifest_path.parent.relative_to(project).as_posix()}/training_metadata.json"
    try:
        registry_metadata = _read_json(_safe_project_file(project, registry_meta_rel))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Registry bundle не содержит читаемый training_metadata.json: {exc}"
    source_info = source_metadata.get("training_info")
    registry_info = registry_metadata.get("training_info") if isinstance(registry_metadata, dict) else None
    if not isinstance(source_info, dict) or not isinstance(registry_info, dict):
        return False, "В исходном run или registry отсутствует training_info"
    for section in ("model", "dataset", "hyperparameters", "ultralytics_train"):
        if source_info.get(section) != registry_info.get(section):
            return False, f"Registry metadata отличается от исходного run в training_info.{section}"

    if tested_metrics is None or tested_run_dir is None or tested_weights is None:
        return False, f"{run_rel}: проверенные test артефакты отсутствуют"
    relative_metric = tested_metrics.relative_to(tested_run_dir).as_posix()
    registry_metric = _safe_project_file(manifest_path.parent, relative_metric)
    if not registry_metric.is_file():
        return False, f"Registry не содержит копию тестовых метрик {relative_metric}"
    if _file_sha256(tested_metrics) != _file_sha256(registry_metric):
        return False, f"Тестовые метрики {relative_metric} в registry отличаются от исходного run"
    return True, f"Registry связан с {run_rel}: checkpoint совпадает по SHA-256, тестовые метрики скопированы из этого run"


def _learn_execution_profile_contract(
    check: dict[str, Any], project: Path, report: dict[str, Any]
) -> tuple[bool, str]:
    active = report.get("learn_execution")
    if not isinstance(active, dict) or active.get("id") not in {"cpu", "cuda"}:
        return False, "Проверка не сохранила выбранный профиль Learn"
    profile_id = str(active["id"])
    device = str(active.get("device") or "")
    try:
        expected = get_execution_profile(device=device, profile=profile_id)
    except (RuntimeError, ValueError) as exc:
        return False, f"Профиль {profile_id} не подтверждён выбранным устройством {device!r}: {exc}"
    if int(active.get("epochs", 0)) != int(expected["epochs"]):
        return False, f"Для профиля {profile_id} ожидалось epochs={expected['epochs']}"

    manifest_rel = str(check.get("dataset_manifest") or "")
    if manifest_rel:
        manifest_path = _safe_project_file(project, manifest_rel)
        if not manifest_path.is_file():
            return False, f"Не найден профильный манифест датасета {manifest_rel}"
        try:
            manifest = _read_json(manifest_path)
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Не удалось прочитать {manifest_rel}: {exc}"
        if not isinstance(manifest, dict):
            return False, f"{manifest_rel} должен содержать JSON-объект"
        expected_counts = {
            "train": int(expected["train_images"]),
            "val": int(expected["val_images"]),
            "test": int(expected["test_images"]),
        }
        if manifest.get("profile") != expected["dataset_profile"]:
            return False, (f"{manifest_rel}: профиль данных {manifest.get('profile')!r}; "
                           f"ожидается {expected['dataset_profile']!r}")
        if manifest.get("split_counts") != expected_counts:
            return False, f"{manifest_rel}: split_counts={manifest.get('split_counts')!r}; ожидается {expected_counts!r}"

    args_paths: list[Path] = []
    if check.get("args_path"):
        args_paths.append(_safe_project_file(project, str(check["args_path"])))
    if check.get("args_glob"):
        args_paths.extend(path for path in _glob_paths(project, str(check["args_glob"])) if path.is_file())
    if check.get("run_paths_file"):
        try:
            run_paths = _read_json(_safe_project_file(project, str(check["run_paths_file"])))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Не удалось прочитать карту запусков: {exc}"
        if not isinstance(run_paths, dict):
            return False, f"{check['run_paths_file']} должен содержать объект с путями запусков"
        args_name = str(check.get("run_args_name") or "train-ultralytics/args.yaml")
        for value in run_paths.values():
            if not isinstance(value, str):
                return False, "Карта запусков содержит некорректный путь"
            args_paths.append(_safe_project_file(project, f"{value}/{args_name}"))
    if check.get("run_id_file"):
        try:
            selection = _read_json(_safe_project_file(project, str(check["run_id_file"])))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Не удалось прочитать выбранный запуск: {exc}"
        run_id = selection.get("run_id") if isinstance(selection, dict) else None
        if not isinstance(run_id, str) or not run_id:
            return False, f"{check['run_id_file']} не содержит run_id"
        args_paths.append(_safe_project_file(project, f"{run_id}/train-ultralytics/args.yaml"))
    minimum_args = int(check.get("minimum_args_files", 0))
    if len(args_paths) < minimum_args:
        return False, f"Найдено {len(args_paths)} файлов args.yaml; требуется не менее {minimum_args}"
    for args_path in args_paths:
        if not args_path.is_file():
            return False, f"Не найден файл параметров обучения {args_path.relative_to(project).as_posix()}"
        try:
            args_data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            return False, f"Не удалось прочитать {args_path.relative_to(project).as_posix()}: {exc}"
        if not isinstance(args_data, dict):
            return False, f"{args_path.relative_to(project).as_posix()} должен содержать YAML-объект"
        if int(args_data.get("epochs") or 0) != int(expected["epochs"]):
            return False, (f"{args_path.relative_to(project).as_posix()}: epochs={args_data.get('epochs')!r}; "
                           f"для профиля {profile_id} ожидается {expected['epochs']}")
        actual_device = args_data.get("device")
        actual_device_text = "" if actual_device is None else str(actual_device)
        if actual_device_text.casefold() != device.casefold():
            return False, (f"{args_path.relative_to(project).as_posix()}: device={actual_device!r}; "
                           f"задание выполнялось на {device!r}")
    return True, (f"Профиль {profile_id}: {expected['train_images']} train-кадров, "
                  f"{expected['epochs']} эпох, устройство {device}")


def _knob_runs_contract(check: dict[str, Any], project: Path, run_context: dict[str, Any]) -> tuple[bool, str]:
    script_rel = str(check.get("script") or "compare_knobs.py")
    script_path = _safe_project_file(project, script_rel)
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)
    except (OSError, SyntaxError) as exc:
        return False, f"Не удалось прочитать параметры {script_rel}: {exc}"
    configured: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {"SIZE_A", "SIZE_B"}:
                try:
                    configured[target.id] = int(ast.literal_eval(node.value))
                except (ValueError, TypeError):
                    configured.pop(target.id, None)
    expected_sizes = [int(value) for value in check.get("expected_sizes") or []]
    if len(expected_sizes) != 2 or [configured.get("SIZE_A"), configured.get("SIZE_B")] != expected_sizes:
        return False, (f"В {script_rel} оставьте SIZE_A={expected_sizes[0] if expected_sizes else '?'}, "
                       f"а SIZE_B задайте {expected_sizes[1] if len(expected_sizes) > 1 else '?'}; "
                       f"найдено {configured!r}")

    report_rel = str(check.get("report") or "runs/detect/knob_comparison.json")
    report_path = _safe_project_file(project, report_rel)
    try:
        report = _read_json(report_path)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Не найден или повреждён отчёт сравнения {report_rel}: {exc}"
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        return False, f"{report_rel}: ожидается schema_version=1"
    report_runs = report.get("runs")
    if not isinstance(report_runs, list) or len(report_runs) != 2:
        return False, f"{report_rel}: должны быть описаны оба запуска"
    report_by_name = {item.get("name"): item for item in report_runs if isinstance(item, dict)}

    active_profile = (run_context.get("learn_execution") or {}).get("id", "cpu")
    expected_epochs_by_profile = check.get("expected_epochs_by_profile") or {}
    expected_epochs = int(expected_epochs_by_profile.get(active_profile, check.get("expected_epochs", 1)))
    controlled_fields = ("epochs", "batch", "device", "model", "data")
    actual_runs: list[dict[str, Any]] = []
    for name, expected_size in zip(("knob_a", "knob_b"), expected_sizes, strict=True):
        run_root = _safe_project_file(project, f"runs/detect/{name}")
        args_path = _safe_project_file(run_root, "args.yaml")
        csv_path = _safe_project_file(run_root, "results.csv")
        checkpoint = _safe_project_file(run_root, "weights/best.pt")
        if not args_path.is_file() or not csv_path.is_file() or not checkpoint.is_file():
            return False, f"{name}: нужны args.yaml, results.csv и weights/best.pt из текущего запуска"
        try:
            args_data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except (OSError, csv.Error, yaml.YAMLError) as exc:
            return False, f"{name}: не удалось прочитать args.yaml/results.csv: {exc}"
        if not isinstance(args_data, dict) or args_data.get("imgsz") != expected_size:
            actual_size = args_data.get("imgsz") if isinstance(args_data, dict) else None
            return False, f"{name}/args.yaml: imgsz={actual_size!r}; ожидается {expected_size}"
        if int(args_data.get("epochs") or 0) != expected_epochs:
            return False, f"{name}/args.yaml: epochs={args_data.get('epochs')!r}; для профиля {active_profile} ожидалось {expected_epochs}"
        if float(args_data.get("batch") or 0) != float(check.get("expected_batch", 1)):
            return False, f"{name}/args.yaml: batch={args_data.get('batch')!r}; ожидалось {check.get('expected_batch', 1)}"
        if not rows:
            return False, f"{name}/results.csv не содержит строк метрик"
        try:
            metric = float(rows[-1].get("metrics/mAP50(B)", ""))
        except (TypeError, ValueError):
            return False, f"{name}/results.csv: последняя строка не содержит числовую mAP50(B)"
        if not math.isfinite(metric) or not 0 <= metric <= 1:
            return False, f"{name}/results.csv: mAP50(B)={metric!r} должна быть конечной и в диапазоне [0,1]"
        report_run = report_by_name.get(name)
        if not isinstance(report_run, dict):
            return False, f"{report_rel}: отсутствует запись {name}"
        try:
            elapsed = float(report_run.get("time_s"))
            reported_metric = float((report_run.get("metrics") or {}).get("mAP50(B)"))
        except (TypeError, ValueError):
            return False, f"{report_rel}: {name} не содержит время и mAP50(B)"
        if not math.isfinite(elapsed) or elapsed <= 0 or reported_metric != metric:
            return False, f"{report_rel}: время или mAP50(B) для {name} не совпадают с фактическим результатом"
        if report_run.get("imgsz") != expected_size:
            return False, f"{report_rel}: {name}.imgsz не совпадает с args.yaml"
        if report_run.get("metrics_source") != f"runs/detect/{name}/results.csv:last":
            return False, f"{report_rel}: {name}.metrics_source должен указывать на последнюю строку results.csv"
        if report_run.get("args_path") != f"runs/detect/{name}/args.yaml":
            return False, f"{report_rel}: {name}.args_path не указывает на фактический args.yaml"
        if report_run.get("checkpoint_path") != f"runs/detect/{name}/weights/best.pt":
            return False, f"{report_rel}: {name}.checkpoint_path не указывает на best.pt запуска"
        for field in controlled_fields:
            if report_run.get(field) != args_data.get(field):
                return False, f"{report_rel}: {name}.{field} не совпадает с args.yaml"
        actual_runs.append(args_data)

    first, second = actual_runs
    for field in controlled_fields:
        if first.get(field) != second.get(field):
            return False, (f"Условия запусков различаются по {field}: "
                           f"knob_a={first.get(field)!r}, knob_b={second.get(field)!r}")
    return True, (
        f"Два новых запуска сравнимы: imgsz={expected_sizes[0]}/{expected_sizes[1]}, "
        f"epochs={first.get('epochs')}, batch={first.get('batch')}, device={first.get('device')}; "
        "args.yaml, checkpoint, CSV и отчёт согласованы"
    )


_NUMBER = r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def _loads_packaged_reference_model(tree: ast.AST) -> bool:
    reference_paths: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "reference_model_path"
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            reference_paths.add(node.targets[0].id)
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call)
                or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)
                or node.targets[0].id != "reference_model"
                or not isinstance(node.value.func, ast.Name) or node.value.func.id != "YOLO"
                or not node.value.args):
            continue
        source = node.value.args[0]
        if (isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.func.id == "str"
                and len(source.args) == 1 and isinstance(source.args[0], ast.Name)
                and source.args[0].id in reference_paths):
            return True
    return False


def _evaluate_static(check: dict[str, Any], project: Path, report: dict[str, Any]) -> tuple[bool, str]:
    kind = check["kind"]
    if kind == "learn_execution_profile_contract":
        return _learn_execution_profile_contract(check, project, report)
    if kind == "file_exists":
        rel = str(check.get("path") or "")
        ok = _safe_project_file(project, rel).is_file()
        return ok, "file present" if ok else f"missing {rel}"
    if kind == "path_glob":
        pattern = str(check.get("pattern") or "")
        ok = _glob_exists(project, pattern)
        return ok, "glob matched" if ok else f"no match for {pattern}"
    if kind == "yaml_key_equals":
        rel = str(check.get("path") or "data.yaml")
        key = str(check.get("key") or "")
        expected = check.get("expected")
        data = yaml.safe_load(_safe_project_file(project, rel).read_text(encoding="utf-8")) or {}
        actual = data.get(key) if isinstance(data, dict) else None
        # names may be list
        ok = actual == expected
        return ok, f"{key}={actual!r}"
    if kind == "json_path_exists":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        data = _read_json(_safe_project_file(project, rel))
        try:
            _json_path_get(data, dotted)
            return True, f"found {dotted}"
        except KeyError:
            return False, f"missing {dotted}"
    if kind == "json_path_equals":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        expected = check.get("expected")
        data = _read_json(_safe_project_file(project, rel))
        try:
            actual = _json_path_get(data, dotted)
        except KeyError:
            return False, f"missing {dotted}"
        ok = actual == expected
        return ok, f"{dotted}={actual!r}"
    if kind == "json_number_between":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        data = _read_json(_safe_project_file(project, rel))
        try:
            actual = float(_json_path_get(data, dotted))
        except (KeyError, TypeError, ValueError):
            return False, f"{rel}:{dotted} отсутствует или не является числом"
        minimum = float(check.get("minimum", -math.inf))
        maximum = float(check.get("maximum", math.inf))
        ok = math.isfinite(actual) and minimum <= actual <= maximum
        return ok, f"{dotted}={actual:g}; ожидается число от {minimum:g} до {maximum:g}"
    if kind == "json_list_length_gte":
        rel = str(check.get("path") or "")
        dotted = str(check.get("json_path") or "")
        data = _read_json(_safe_project_file(project, rel))
        try:
            value = _json_path_get(data, dotted)
        except KeyError:
            return False, f"{rel}:{dotted} отсутствует"
        minimum = int(check.get("minimum", 1))
        if not isinstance(value, list):
            return False, f"{dotted} должен быть списком"
        ok = len(value) >= minimum
        return ok, f"{dotted}: найдено {len(value)}, требуется не менее {minimum}"
    if kind == "reference_model_comparison":
        report_rel = str(check.get("report") or "runs/detect/learn_val/validation_report.json")
        payload = _read_json(_safe_project_file(project, report_rel))
        current = payload.get("metrics")
        reference = payload.get("reference")
        if not isinstance(current, dict) or not isinstance(reference, dict):
            return False, f"{report_rel}: отсутствует сравнение ученической и эталонной модели"
        expected_imgsz = int(check.get("expected_imgsz", payload.get("imgsz", -1)))
        if payload.get("imgsz") != expected_imgsz or reference.get("imgsz") != expected_imgsz:
            return False, f"Сравнение должно использовать одинаковый imgsz={expected_imgsz}"
        try:
            from smartrain.core.training.course_reference_model import reference_model_path

            reference_path = reference_model_path()
            expected_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
        except (OSError, ValueError) as exc:
            return False, f"Не удалось проверить эталонный checkpoint из пакета: {exc}"
        if reference.get("checkpoint_sha256") != expected_hash:
            return False, "SHA-256 эталонного checkpoint в отчёте не совпадает с packaged моделью курса"
        current_classes = payload.get("per_class")
        reference_classes = reference.get("per_class")
        if not isinstance(current_classes, list) or not isinstance(reference_classes, list):
            return False, "В отчёте нужны таблицы метрик по классам для обеих моделей"
        if len(current_classes) != 2 or len(reference_classes) != 2:
            return False, "Для каждой модели ожидаются ровно две строки метрик: helmet и vest"
        current_names = {str(row.get("name")) for row in current_classes if isinstance(row, dict)}
        reference_names = {str(row.get("name")) for row in reference_classes if isinstance(row, dict)}
        if current_names != {"helmet", "vest"} or reference_names != current_names:
            return False, "Сравнение должно содержать одинаковые классы helmet и vest"
        expected_dirs = ("runs/detect/learn_val", "runs/detect/learn_reference_val")
        reported_dirs = (payload.get("result_dir"), reference.get("result_dir"))
        if reported_dirs != expected_dirs:
            return False, "Отчёт должен ссылаться на свежие каталоги результатов обеих val-проверок"
        for directory in expected_dirs:
            result_dir = _safe_project_file(project, directory)
            if not result_dir.is_dir() or not (result_dir / "BoxPR_curve.png").is_file():
                return False, f"{directory}: не найден свежий график Precision–Recall этой оценки"
        metric_names = ("precision", "recall", "map50", "map50_95")
        for label, metrics in (("ученическая", current), ("эталонная", reference.get("metrics"))):
            if not isinstance(metrics, dict):
                return False, f"В отчёте отсутствуют метрики {label} модели"
            for name in metric_names:
                try:
                    value = float(metrics[name])
                except (KeyError, TypeError, ValueError):
                    return False, f"В отчёте нет числовой метрики {label} модели {name}"
                if not math.isfinite(value) or not 0 <= value <= 1:
                    return False, f"Метрика {label} модели {name} должна быть конечной и в диапазоне 0..1"
        for label, rows in (("ученическая", current_classes), ("эталонная", reference_classes)):
            for row in rows:
                if not isinstance(row, dict):
                    return False, f"Таблица метрик {label} модели содержит некорректную строку"
                for name in metric_names:
                    try:
                        value = float(row[name])
                    except (KeyError, TypeError, ValueError):
                        return False, f"Нет числовой метрики {label} модели для класса {row.get('name')!r}: {name}"
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        return False, f"Метрика {label} модели для класса {row.get('name')!r}: {name} должна быть в диапазоне 0..1"
        script_rel = str(check.get("script") or "val.py")
        try:
            tree = ast.parse(_safe_project_file(project, script_rel).read_text(encoding="utf-8"), filename=script_rel)
        except (OSError, SyntaxError) as exc:
            return False, f"Не удалось проверить скрипт сравнения {script_rel}: {exc}"
        resolves_reference = _loads_packaged_reference_model(tree)
        evaluates_reference = any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "val"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "reference_model"
            for node in ast.walk(tree)
        )
        imgsz_default = None
        val_inputs: dict[str, tuple[str, str]] = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument" and node.args):
                try:
                    if ast.literal_eval(node.args[0]) == "--imgsz":
                        default = next((kw.value for kw in node.keywords if kw.arg == "default"), None)
                        if default is not None:
                            imgsz_default = int(ast.literal_eval(default))
                except (ValueError, TypeError):
                    pass
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "val" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"model", "reference_model"}):
                keywords = {kw.arg: kw.value for kw in node.keywords}
                image_size = keywords.get("imgsz")
                data = keywords.get("data")
                device = keywords.get("device")
                if (isinstance(image_size, ast.Attribute) and isinstance(image_size.value, ast.Name)
                        and image_size.value.id == "args" and image_size.attr == "imgsz"
                        and data is not None and device is not None):
                    val_inputs[node.func.value.id] = (ast.dump(data), ast.dump(device))
        if imgsz_default != expected_imgsz:
            return False, f"{script_rel}: default --imgsz должен быть {expected_imgsz}, получен {imgsz_default!r}"
        if not resolves_reference or not evaluates_reference or "model" not in val_inputs:
            return False, f"{script_rel} должен загружать обе модели и выполнить model.val для ученической и эталонной"
        if val_inputs.get("model") != val_inputs.get("reference_model"):
            return False, "Обе модели должны оцениваться с одинаковыми data и device и использовать args.imgsz"
        return True, f"Две модели сверены на одном val-наборе при imgsz={expected_imgsz}; SHA эталона подтверждён"
    if kind == "prediction_comparison":
        report_rel = str(check.get("report") or "runs/detect/learn_predict_comparison/prediction_report.json")
        report_path = _safe_project_file(project, report_rel)
        payload = _read_json(report_path)
        try:
            baseline = payload["baseline"]
            selected = payload["selected"]
            reference = payload["reference"]
            if not all(isinstance(item, dict) for item in (baseline, selected, reference)):
                return False, "prediction_report.json должен содержать объект для baseline, selected и reference"
            expected_conf = float(check["expected_selected_conf"])
            baseline_conf = float(baseline["conf"])
            selected_conf = float(selected["conf"])
            if baseline_conf != 0.25 or selected_conf != expected_conf:
                return False, (f"в отчёте conf baseline/selected={baseline_conf:g}/{selected_conf:g}; "
                               f"ожидается 0.25/{expected_conf:g}")
            if selected_conf > baseline_conf:
                return False, "сравнение должно снижать или сохранять conf относительно 0.25"
            if baseline.get("imgsz") != selected.get("imgsz"):
                return False, "для сравнения нужны одинаковые imgsz"
            if reference.get("conf") != expected_conf or reference.get("imgsz") != selected.get("imgsz"):
                return False, "эталон и ученическая модель должны использовать одинаковые conf и imgsz"
            baseline_rows = baseline.get("frames") or []
            selected_rows = selected.get("frames") or []
            if (not isinstance(baseline_rows, list) or not isinstance(selected_rows, list)
                    or any(not isinstance(row, dict) for row in baseline_rows + selected_rows)):
                return False, "prediction_report.json должен содержать списки записей кадров"
            if {row.get("name") for row in baseline_rows if isinstance(row, dict)} != {
                row.get("name") for row in selected_rows if isinstance(row, dict)
            }:
                return False, "два прогона использовали разные кадры"
            frames = list(project.glob("dataset/test/images/*"))
            frames = [path for path in frames if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"}]
            expected_frames = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frames}
            if not expected_frames:
                return False, "dataset/test/images не содержит входных кадров"
            reference_rows = reference.get("frames") or []
            if (not isinstance(reference_rows, list)
                    or any(not isinstance(row, dict) for row in reference_rows)):
                return False, "prediction_report.json должен содержать список кадров эталонной модели"
            if {row.get("name") for row in reference_rows} != {row.get("name") for row in selected_rows}:
                return False, "эталонная и ученическая модели должны обработать те же test-кадры"
            for label, group in (("baseline", baseline), ("selected", selected), ("reference", reference)):
                rows = group.get("frames")
                if (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
                        or len(rows) != len(expected_frames)
                        or {row.get("name") for row in rows} != set(expected_frames)):
                    return False, f"{label}: отчёт не содержит каждый test-кадр ровно один раз"
                for row in rows:
                    name = row.get("name")
                    if row.get("sha256") != expected_frames.get(name):
                        return False, f"{label}: hash входного кадра {name!r} не совпадает с test-набором"
                    count = row.get("box_count")
                    classes = row.get("class_counts")
                    if not isinstance(count, int) or count < 0 or not isinstance(classes, dict):
                        return False, f"{label}: неверный список числа рамок для {name!r}"
                    if any(not isinstance(value, int) or value < 0 for value in classes.values()) or sum(classes.values()) != count:
                        return False, f"{label}: число рамок и классы не согласованы для {name!r}"
            before = {row["name"]: row["box_count"] for row in baseline["frames"]}
            after = {row["name"]: row["box_count"] for row in selected["frames"]}
            if any(after[name] < count for name, count in before.items()):
                return False, "при меньшем conf число рамок не должно уменьшаться на том же кадре"
            checkpoint = _safe_project_file(project, str(payload.get("checkpoint") or ""))
            if (not checkpoint.is_file()
                    or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != payload.get("checkpoint_sha256")):
                return False, "checkpoint в отчёте отсутствует или его SHA-256 не совпадает"
            from smartrain.core.training.course_reference_model import reference_model_path

            packaged_reference = reference_model_path()
            reference_hash = hashlib.sha256(packaged_reference.read_bytes()).hexdigest()
            if (reference.get("checkpoint_sha256") != reference_hash
                    or reference.get("checkpoint") != "course:assets/learn_reference/checkpoint/smartrain-learn-reference.pt"):
                return False, "эталонный checkpoint в отчёте не совпадает с упакованной моделью курса"
            source = _safe_project_file(project, str(check.get("script") or "predict.py"))
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=source.name)
            if not _loads_packaged_reference_model(tree):
                return False, "predict.py должен загружать закреплённый checkpoint через reference_model_path()"
            configured_conf = None
            infer_wiring_ok = False
            baseline_call_ok = False
            selected_call_ok = False
            reference_call_ok = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument" and node.args:
                    try:
                        flag = ast.literal_eval(node.args[0])
                    except (ValueError, TypeError):
                        flag = None
                    if flag == "--conf":
                        keyword = next((kw for kw in node.keywords if kw.arg == "default"), None)
                        if keyword is not None:
                            configured_conf = float(ast.literal_eval(keyword.value))
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "predict_at" and len(node.args) >= 2):
                    try:
                        confidence = ast.literal_eval(node.args[1])
                    except (ValueError, TypeError):
                        confidence = None
                    selected_model = node.args[0]
                    if (confidence == 0.25 and isinstance(selected_model, ast.Name)
                            and selected_model.id == "model"):
                        baseline_call_ok = True
                    if (isinstance(selected_model, ast.Name) and selected_model.id == "model"
                            and isinstance(node.args[1], ast.Attribute)
                            and isinstance(node.args[1].value, ast.Name)
                            and node.args[1].value.id == "args" and node.args[1].attr == "conf"):
                        selected_call_ok = True
                    if (isinstance(selected_model, ast.Name) and selected_model.id == "reference_model"
                            and isinstance(node.args[1], ast.Attribute)
                            and isinstance(node.args[1].value, ast.Name)
                            and node.args[1].value.id == "args" and node.args[1].attr == "conf"):
                        reference_call_ok = True
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "predict" and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "selected_model"):
                    keywords = {kw.arg: kw.value for kw in node.keywords}
                    source_value = keywords.get("source")
                    source_ok = isinstance(source_value, ast.Name) and source_value.id == "source"
                    if (isinstance(source_value, ast.Call) and isinstance(source_value.func, ast.Name)
                            and source_value.func.id == "str" and len(source_value.args) == 1
                            and isinstance(source_value.args[0], ast.Name)
                            and source_value.args[0].id == "source"):
                        source_ok = True
                    infer_wiring_ok = (
                        isinstance(keywords.get("conf"), ast.Name)
                        and keywords["conf"].id == "confidence"
                        and source_ok
                        and isinstance(keywords.get("imgsz"), ast.Constant)
                        and keywords["imgsz"].value == 64
                    )
            if configured_conf != expected_conf:
                return False, f"default параметра --conf в predict.py={configured_conf!r}; ожидается {expected_conf:g}"
            if not (baseline_call_ok and selected_call_ok and reference_call_ok and infer_wiring_ok):
                return False, "predict.py должен выполнить baseline, изменённый conf и reference-модель на тех же кадрах"
            for group in (baseline, selected, reference):
                output_dir = _safe_project_file(project, str(group.get("output_dir") or ""))
                saved = [path for path in output_dir.glob("*") if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}] if output_dir.is_dir() else []
                if len(saved) < len(expected_frames):
                    return False, f"{output_dir.name}: сохранены не все изображения predict"
            return True, f"conf=0.25/{expected_conf:g}; {len(expected_frames)} общих кадров, рамки и checkpoint сверены"
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            return False, f"prediction report is incomplete or invalid: {exc}"
    if kind == "onnx_parity_report":
        report_rel = str(check.get("report") or "runs/detect/learn_export/parity_report.json")
        report_path = _safe_project_file(project, report_rel)
        payload = _read_json(report_path)
        try:
            imgsz = int(check["imgsz"])
            expected_shape = [1, 3, imgsz, imgsz]
            if payload.get("status") != "passed" or payload.get("input_shape") != expected_shape:
                return False, f"ONNX input shape должен быть {expected_shape}, получен {payload.get('input_shape')!r}"
            if float(payload.get("rtol")) != 1e-3 or float(payload.get("atol")) != 1e-4:
                return False, "В отчёте должны быть исходные допуски rtol=1e-3 и atol=1e-4"
            weights = _safe_project_file(project, str(check.get("weights") or ""))
            onnx_path = _safe_project_file(project, str(check.get("onnx") or ""))
            if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != payload.get("weights_sha256"):
                return False, "Checkpoint из отчёта отсутствует или SHA-256 не совпадает"
            if not onnx_path.is_file() or hashlib.sha256(onnx_path.read_bytes()).hexdigest() != payload.get("onnx_sha256"):
                return False, "ONNX из отчёта отсутствует или SHA-256 не совпадает"
            frames_dir = _safe_project_file(project, str(check.get("images") or "dataset/test/images"))
            expected_frames = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in frames_dir.iterdir()
                if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"}
            }
            comparisons = payload.get("comparisons")
            minimum = int(check.get("minimum_frames", 1))
            if not isinstance(comparisons, list) or len(comparisons) != len(expected_frames) or len(comparisons) < minimum:
                return False, f"ONNX сверил {len(comparisons) if isinstance(comparisons, list) else 0} кадров; ожидается {len(expected_frames)}"
            if {row.get("image") for row in comparisons} != set(expected_frames):
                return False, "ONNX сверка использовала не все исходные test-кадры"
            for row in comparisons:
                if row.get("sha256") != expected_frames.get(row.get("image")):
                    return False, f"Хеш кадра {row.get('image')!r} в parity-отчёте не совпадает"
                error = float(row.get("max_abs_error"))
                if not math.isfinite(error) or error < 0:
                    return False, f"Для кадра {row.get('image')!r} записана некорректная ошибка сверки"
            source = _safe_project_file(project, str(check.get("script") or "export.py"))
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=source.name)
            configured_imgsz = None
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != "add_argument" or not node.args:
                    continue
                try:
                    flag = ast.literal_eval(node.args[0])
                except (ValueError, TypeError):
                    continue
                if flag == "--imgsz":
                    keyword = next((kw for kw in node.keywords if kw.arg == "default"), None)
                    if keyword is not None:
                        configured_imgsz = int(ast.literal_eval(keyword.value))
                        break
            if configured_imgsz != imgsz:
                return False, f"default --imgsz в export.py={configured_imgsz!r}; ожидается {imgsz}"
            return True, f"ONNX {expected_shape} сопоставлен с PyTorch на {len(comparisons)} кадрах"
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            return False, f"ONNX parity report is incomplete or invalid: {exc}"
    if kind == "scan_index_contract":
        expected_name = str(check.get("expected_name") or "")
        script_rel = str(check.get("script") or "setup_and_scan.py")
        script_path = _safe_project_file(project, script_rel)
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)
        configured_name = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(target, ast.Name) and target.id == "DATASET_NAME" for target in node.targets):
                try:
                    configured_name = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        if configured_name != expected_name:
            return False, f"В {script_rel} DATASET_NAME={configured_name!r}; ожидается {expected_name!r}"
        index_path = _safe_project_file(project, "datasets/datasets_info.json")
        if not index_path.is_file():
            return False, "scan не создал datasets/datasets_info.json"
        index = _read_json(index_path)
        entry = index.get(expected_name) if isinstance(index, dict) else None
        if not isinstance(entry, dict):
            return False, f"В индексе отсутствует новый ключ {expected_name!r}"
        if entry.get("classes") != {"helmet": 0, "vest": 1}:
            return False, f"Индекс {expected_name}: ожидаются classes helmet=0, vest=1; получено {entry.get('classes')!r}"
        if int(entry.get("elements_count") or 0) <= 0:
            return False, f"Индекс {expected_name}: elements_count должен быть положительным"
        if str(entry.get("data_path") or "").replace("\\", "/") != f"datasets/{expected_name}":
            return False, f"Индекс {expected_name}: data_path не указывает в datasets/{expected_name}"
        if str(entry.get("source_ref") or "").replace("\\", "/") != f"raw_data/{expected_name}":
            return False, f"Индекс {expected_name}: source_ref не указывает в raw_data/{expected_name}"
        if not _safe_project_file(project, f"raw_data/{expected_name}").is_dir():
            return False, f"Исходный набор raw_data/{expected_name} отсутствует"
        if not _safe_project_file(project, f"datasets/{expected_name}").is_dir():
            return False, f"Рабочая копия datasets/{expected_name} отсутствует"
        for field in ("source_signature", "dataset_hash"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                return False, f"Индекс {expected_name}: отсутствует {field}"
        passport_path = _safe_project_file(project, f"datasets/{expected_name}/dataset_passport.json")
        if not passport_path.is_file():
            return False, f"Не создан паспорт datasets/{expected_name}/dataset_passport.json"
        passport = _read_json(passport_path)
        if (passport.get("command") != "scan"
                or (passport.get("created_dataset") or {}).get("name") != expected_name
                or not passport.get("source_dataset")):
            return False, f"Паспорт набора {expected_name} не связан с результатом scan"
        summary_path = _safe_project_file(project, "datasets/datasets_scan_summary.json")
        if not summary_path.is_file():
            return False, "scan не создал datasets/datasets_scan_summary.json"
        summary = _read_json(summary_path)
        datasets_summary = summary.get("datasets") if isinstance(summary, dict) else None
        if (not isinstance(datasets_summary, dict)
                or expected_name not in (datasets_summary.get("final") or [])
                or expected_name not in (datasets_summary.get("added") or [])):
            return False, f"Сводка scan не показывает добавление набора {expected_name}"
        return True, f"Индекс, исходник, {entry['elements_count']} кадров и паспорт {expected_name} сверены"
    if kind == "knob_runs_contract":
        return _knob_runs_contract(check, project, report)
    if kind == "balance_strategy_contract":
        script_rel = str(check.get("script") or "prep.py")
        script_path = _safe_project_file(project, script_rel)
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)
        configured_strategy = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(target, ast.Name) and target.id == "STRATEGY" for target in node.targets):
                try:
                    configured_strategy = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        expected_strategy = str(check.get("expected_strategy") or "")
        if configured_strategy != expected_strategy:
            return False, f"В {script_rel} STRATEGY={configured_strategy!r}; ожидается {expected_strategy!r}"

        source_rel = str(check.get("source") or "raw_data/prep_source")
        output_rel = str(check.get("output") or "datasets/prep_demo")
        source_root = _safe_project_file(project, source_rel)
        output_root = _safe_project_file(project, output_rel)
        source_yaml = source_root / "data.yaml"
        output_yaml = output_root / "data.yaml"
        manifest_path = output_root / "balance_manifest.json"
        for path, label in ((source_yaml, "исходный data.yaml"), (output_yaml, "выходной data.yaml"),
                            (manifest_path, "balance_manifest.json")):
            if not path.is_file():
                return False, f"Не найден {label}: {path.relative_to(project).as_posix()}"
        try:
            source_data = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
            output_data = yaml.safe_load(output_yaml.read_text(encoding="utf-8")) or {}
            manifest = _read_json(manifest_path)
        except (OSError, yaml.YAMLError, json.JSONDecodeError) as exc:
            return False, f"Не удалось прочитать отчёт балансировки или data.yaml: {exc}"
        if manifest.get("strategy") != expected_strategy:
            return False, f"В balance_manifest.json strategy={manifest.get('strategy')!r}; ожидалась {expected_strategy!r}"
        if source_data.get("names") != output_data.get("names"):
            return False, "После balance изменился список классов исходного набора"

        def class_name_map(data: dict[str, Any]) -> dict[int, str]:
            names = data.get("names") or []
            if isinstance(names, dict):
                return {int(key): str(value) for key, value in names.items()}
            return {index: str(value) for index, value in enumerate(names)}

        id_to_name = class_name_map(source_data)
        rare_class = str(check.get("rare_class") or "vest")
        if rare_class not in id_to_name.values():
            return False, f"В исходном data.yaml нет редкого класса {rare_class!r}"

        def split_files(root: Path, split: str, kind_name: str) -> list[Path]:
            directory = root / split / kind_name
            return sorted(path for path in directory.glob("*") if path.is_file()) if directory.is_dir() else []

        def class_counts(root: Path) -> tuple[dict[str, int], int]:
            labels = split_files(root, "train", "labels")
            counts: dict[str, int] = {}
            for label_path in labels:
                for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"{label_path.name}:{line_no}: ожидалась строка YOLO из 5 полей")
                    class_id = int(fields[0])
                    if class_id not in id_to_name:
                        raise ValueError(f"{label_path.name}:{line_no}: неизвестный class_id={class_id}")
                    name = id_to_name[class_id]
                    counts[name] = counts.get(name, 0) + 1
            images = split_files(root, "train", "images")
            if len(images) != len(labels):
                raise ValueError(f"train: изображений {len(images)}, файлов разметки {len(labels)}")
            return counts, len(images)

        try:
            source_counts, source_images = class_counts(source_root)
            output_counts, output_images = class_counts(output_root)
        except (OSError, ValueError) as exc:
            return False, f"Некорректная train-разметка: {exc}"
        source_rare = int(source_counts.get(rare_class, 0))
        output_rare = int(output_counts.get(rare_class, 0))
        if source_rare <= 0:
            return False, f"В исходном train нет объектов редкого класса {rare_class!r}"
        if expected_strategy == "copy":
            if source_images != output_images or source_counts != output_counts:
                return False, (f"copy изменил train: кадры {source_images}→{output_images}, "
                               f"классы {source_counts!r}→{output_counts!r}")
        elif expected_strategy == "oversample":
            if output_images <= source_images:
                return False, f"oversample не увеличил число train-кадров: {source_images}→{output_images}"
            if output_rare <= source_rare:
                return False, (f"Число объектов {rare_class} в train не выросло: "
                               f"{source_rare}→{output_rare}")
        else:
            return False, f"Для проверки balance_strategy_contract не поддерживается {expected_strategy!r}"

        for split in ("val", "test"):
            for kind_name in ("images", "labels"):
                source_files = split_files(source_root, split, kind_name)
                output_files = split_files(output_root, split, kind_name)
                source_hashes = sorted(_file_sha256(path) for path in source_files)
                output_hashes = sorted(_file_sha256(path) for path in output_files)
                if source_hashes != output_hashes:
                    return False, f"balance изменил {split}/{kind_name}; оценочные данные должны сохраниться"

        detail = (
            f"{expected_strategy}: train {source_images}→{output_images} кадров; "
            f"{rare_class} {source_rare}→{output_rare}; val/test побайтно сохранены"
        )
        return True, detail
    if kind == "training_run_image_size":
        expected = int(check.get("expected"))
        pattern = str(check.get("pattern") or "runs/**/training_metadata.json")
        metadata_paths = [path for path in _glob_paths(project, pattern) if path.is_file()]
        if not metadata_paths:
            return False, f"Не найден свежий training_metadata.json по шаблону {pattern}"
        diagnostics = []
        for metadata_path in metadata_paths:
            relative = metadata_path.relative_to(project).as_posix()
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                diagnostics.append(f"{relative}: невозможно прочитать metadata ({exc})")
                continue
            if not isinstance(metadata, dict):
                diagnostics.append(f"{relative}: metadata должна содержать JSON-объект")
                continue
            status_data = metadata.get("status")
            training_status = status_data.get("training") if isinstance(status_data, dict) else {}
            training_status = training_status if isinstance(training_status, dict) else {}
            if training_status.get("success") is not True:
                diagnostics.append(f"{relative}: обучение не отмечено как успешное")
                continue
            training_info = metadata.get("training_info")
            training_info = training_info if isinstance(training_info, dict) else {}
            hyperparameters = training_info.get("hyperparameters")
            hyperparameters = hyperparameters if isinstance(hyperparameters, dict) else {}
            recorded_size = hyperparameters.get("image_size")
            if recorded_size != expected:
                diagnostics.append(
                    f"{relative}: training_info.hyperparameters.image_size={recorded_size!r}; ожидается {expected}"
                )
                continue
            train_summary = training_info.get("ultralytics_train")
            train_summary = train_summary if isinstance(train_summary, dict) else {}
            actual_size = train_summary.get("imgsz")
            if actual_size != expected:
                diagnostics.append(
                    f"{relative}: training_info.ultralytics_train.imgsz={actual_size!r}; ожидается {expected}"
                )
                continue
            args_paths = [
                path for path in metadata_path.parent.rglob("args.yaml")
                if path.is_file() and "tests" not in path.relative_to(metadata_path.parent).parts
            ]
            if not args_paths:
                diagnostics.append(f"{relative}: рядом с run отсутствует args.yaml")
                continue
            args_match = None
            args_error = None
            for args_path in args_paths:
                try:
                    args_data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
                except (OSError, yaml.YAMLError) as exc:
                    args_error = f"{args_path.relative_to(project).as_posix()}: {exc}"
                    continue
                if args_data.get("imgsz") == expected:
                    args_match = args_path
                    break
                args_error = (
                    f"{args_path.relative_to(project).as_posix()}: imgsz={args_data.get('imgsz')!r}; "
                    f"ожидается {expected}"
                )
            if args_match is None:
                diagnostics.append(args_error or f"{relative}: не удалось подтвердить imgsz в args.yaml")
                continue
            return True, (
                f"{relative}: размер {expected} подтверждён в metadata, параметрах Ultralytics и "
                f"{args_match.relative_to(project).as_posix()}"
            )
        return False, diagnostics[0] if diagnostics else f"Нет успешного run с imgsz={expected}"
    if kind == "analysis_comparison_contract":
        return _analysis_comparison_contract(check, project)
    if kind == "tested_run_contract":
        ok, detail, *_ = _tested_run_contract(project)
        return ok, detail
    if kind == "registry_promotion_contract":
        return _registry_promotion_contract(check, project)
    if kind == "merge_class_contract":
        expected_classes = [str(value) for value in check.get("expected_classes") or []]
        script_rel = str(check.get("script") or "setup_and_merge.py")
        script_path = _safe_project_file(project, script_rel)
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)
        configured_classes = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(target, ast.Name) and target.id == "CLASSES" for target in node.targets):
                try:
                    configured_classes = str(ast.literal_eval(node.value)).split(",")
                except (ValueError, TypeError):
                    pass
        if configured_classes != expected_classes:
            return False, f"В {script_rel} CLASSES={configured_classes!r}; ожидается {expected_classes!r}"
        output_yaml = _safe_project_file(project, str(check.get("output_yaml") or "datasets/merged_demo/data.yaml"))
        if not output_yaml.is_file():
            return False, f"merge не создал {output_yaml.relative_to(project).as_posix()}"
        output_data = yaml.safe_load(output_yaml.read_text(encoding="utf-8")) or {}
        if output_data.get("nc") != 1 or output_data.get("names") != expected_classes:
            return False, f"В выходном data.yaml ожидается nc=1 и names={expected_classes!r}"

        def label_rows(yaml_path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            base_value = data.get("path", ".")
            base = Path(str(base_value))
            base = base.resolve() if base.is_absolute() else (yaml_path.parent / base).resolve()
            if base != project.resolve() and project.resolve() not in base.parents:
                raise ValueError(f"{yaml_path.name}: путь датасета выходит за пределы проекта")
            rows = []
            for split in ("train", "val", "test"):
                value = data.get(split)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{yaml_path.name}: отсутствует split {split}")
                images = Path(value)
                images = images.resolve() if images.is_absolute() else (base / images).resolve()
                if project.resolve() not in images.parents:
                    raise ValueError(f"{yaml_path.name}: split {split} выходит за пределы проекта")
                labels = images.parent / "labels"
                for label in sorted(labels.glob("*.txt")):
                    for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
                        fields = line.split()
                        if len(fields) != 5:
                            raise ValueError(f"{label.name}:{line_no}: неверная строка разметки")
                        class_id = int(fields[0])
                        coordinates = tuple(round(float(value), 6) for value in fields[1:])
                        rows.append((class_id, coordinates))
            return rows

        source_yaml = _safe_project_file(project, str(check.get("source_yaml") or "raw_data/learn_demo/data.yaml"))
        if not source_yaml.is_file():
            return False, "Не найден исходный data.yaml для сравнения разметки"
        source_rows = label_rows(source_yaml)
        output_rows = label_rows(output_yaml)
        expected_vest = sorted(coordinates for class_id, coordinates in source_rows if class_id == 1)
        actual_vest = sorted(coordinates for class_id, coordinates in output_rows if class_id == 0)
        unexpected = sum(class_id != 0 for class_id, _ in output_rows)
        if unexpected:
            return False, f"В выходной разметке осталось {unexpected} строк с ID, отличным от 0"
        if not expected_vest or actual_vest != expected_vest:
            return False, (f"Число/координаты объектов vest не совпадают после merge: "
                           f"исходник={len(expected_vest)}, результат={len(actual_vest)}")
        return True, f"В {len(actual_vest)} строках разметки vest перенумерован в class_id=0; helmet исключён"
    if kind == "dataset_valid":
        return _dataset_valid(project, str(check.get("dataset") or "dataset"))
    if kind == "dataset_config_valid":
        return _dataset_config_valid(project, check)
    if kind == "yaml_dataset_valid":
        pattern = str(check.get("pattern") or check.get("path") or "**/data.yaml")
        invalid_details = []
        for path in _glob_paths(project, pattern):
            if not path.is_file():
                continue
            relative = path.relative_to(project).as_posix()
            ok, detail = _dataset_config_valid(project, {
                "path": relative,
                "required_splits": check.get("required_splits") or ["train", "val", "test"],
                "expected_names": check.get("expected_names"),
            })
            if ok:
                return True, f"{relative}: {detail}"
            invalid_details.append(f"{relative}: {detail}")
        if invalid_details:
            return False, invalid_details[0]
        return False, f"no data.yaml found matching {pattern}"
    if kind == "csv_has_data":
        pattern = str(check.get("pattern") or check.get("path") or "")
        candidates = _glob_paths(project, pattern)
        for path in candidates:
            if not path.is_file():
                continue
            rows = [line for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if line.strip()]
            if len(rows) < 2:
                continue
            required = [str(column).casefold() for column in check.get("required_columns") or []]
            header = [column.strip().casefold() for column in rows[0].split(",")]
            if all(column in header for column in required):
                return True, f"{path.relative_to(project).as_posix()}: {len(rows) - 1} data rows"
        return False, f"no non-empty CSV matched {pattern}"
    if kind == "torch_checkpoint_valid":
        pattern = str(check.get("pattern") or check.get("path") or "**/best.pt")
        for path in _glob_paths(project, pattern):
            if not path.is_file() or path.stat().st_size < 1024 or not zipfile.is_zipfile(path):
                continue
            try:
                with zipfile.ZipFile(path) as archive:
                    names = archive.namelist()
                    has_pickle = any(name.endswith("data.pkl") for name in names)
                    has_tensor_storage = any(name.endswith("data/0") for name in names)
                    if has_pickle and has_tensor_storage and archive.testzip() is None:
                        return True, f"valid Torch checkpoint archive: {path.relative_to(project).as_posix()}"
            except (OSError, zipfile.BadZipFile):
                continue
        return False, f"no valid Torch checkpoint matched {pattern}"
    if kind == "onnx_model_valid":
        pattern = str(check.get("pattern") or check.get("path") or "**/*.onnx")
        candidates = [path for path in _glob_paths(project, pattern) if path.is_file()]
        if not candidates:
            return False, f"no ONNX file matched {pattern}"
        try:
            import onnx
        except ModuleNotFoundError as exc:
            raise RuntimeError("проверка ONNX недоступна: установите зависимость onnx") from exc
        for path in candidates:
            try:
                model = onnx.load(str(path), load_external_data=False)
                onnx.checker.check_model(model)
                return True, f"valid ONNX model: {path.relative_to(project).as_posix()}"
            except Exception as exc:  # noqa: BLE001 - malformed export is a learner-facing failed check
                return False, f"ONNX model is unreadable: {exc}"
        return False, f"no readable ONNX file matched {pattern}"
    if kind == "yaml_path_equals":
        rel = str(check.get("path") or "data.yaml")
        dotted = str(check.get("yaml_path") or "")
        data = yaml.safe_load(_safe_project_file(project, rel).read_text(encoding="utf-8")) or {}
        try:
            actual = _json_path_get(data, dotted)
        except KeyError:
            return False, f"в {rel} нет ключа {dotted}"
        expected = check.get("expected")
        ok = actual == expected
        return ok, f"{dotted}={actual!r}" if ok else f"{dotted}={actual!r}, ожидается {expected!r}"
    if kind == "text_file_matches":
        rel = str(check.get("path") or "")
        path = _safe_project_file(project, rel)
        if not path.is_file():
            return False, f"нет файла {rel}"
        text = path.read_text(encoding="utf-8", errors="replace")
        pattern = str(check.get("pattern") or "")
        ok = re.search(pattern, text, re.MULTILINE) is not None
        return ok, "содержимое соответствует заданию" if ok else str(check.get("hint") or f"в {rel} нет нужного фрагмента")
    if kind == "yolo_label_row":
        return _yolo_label_row(check, project)
    if kind == "files_count_gte":
        pattern = str(check.get("pattern") or "")
        minimum = int(check.get("minimum") or 1)
        count = sum(1 for path in _glob_paths(project, pattern) if path.is_file() or path.is_dir())
        ok = count >= minimum
        return ok, f"найдено {count} по шаблону {pattern}; нужно не меньше {minimum}"
    if kind == "stdout_number_between":
        prefix = str(check.get("prefix") or "")
        match = re.search(re.escape(prefix) + _NUMBER, report.get("stdout") or "")
        if not match:
            return False, f"В выводе нет числового значения после {prefix!r}"
        value = float(match.group(1))
        minimum = float(check.get("minimum", -math.inf))
        maximum = float(check.get("maximum", math.inf))
        ok = math.isfinite(value) and minimum <= value <= maximum
        return ok, f"{prefix}{value:g}; ожидается значение от {minimum:g} до {maximum:g}"
    if kind == "stdout_matches":
        pattern = str(check.get("pattern") or "")
        ok = re.search(pattern, report.get("stdout") or "", re.MULTILINE) is not None
        return ok, "вывод соответствует заданию" if ok else str(check.get("hint") or f"в выводе нет строки вида {pattern!r}")
    if kind == "stdout_contains":
        expected = str(check.get("expected") or "")
        text = report.get("stdout") or ""
        ok = expected in text
        return ok, "stdout matched" if ok else f"stdout missing {expected!r}"
    if kind == "stdout_equals":
        expected = str(check.get("expected") or "")
        text = (report.get("stdout") or "").strip()
        ok = text == expected.strip()
        return ok, "stdout equals" if ok else "stdout mismatch"
    if kind == "project_review":
        readme = project / str(check.get("readme") or "README.md")
        if not readme.is_file():
            return False, "README.md missing"
        min_chars = int(check.get("min_readme_chars") or 40)
        if len(readme.read_text(encoding="utf-8").strip()) < min_chars:
            return False, "README too short"
        ok, detail = _validate_readme(project, check)
        if not ok:
            return False, detail
        for pattern in check.get("expect_files") or []:
            if not _glob_exists(project, str(pattern)):
                return False, f"missing artifact {pattern}"
        return True, "project review ok"
    if kind == "workspace_layout_contract":
        rel = str(check.get("readme") or "README.md")
        path = _safe_project_file(project, rel)
        if not path.is_file():
            return False, f"не найден {rel}"
        text = path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"(?ms)^```ya?ml\s*\n(.*?)^```\s*$", text)
        if not match:
            return False, "В README добавьте fenced YAML-блок с workspace_check"
        try:
            payload = yaml.safe_load(match.group(1))
        except yaml.YAMLError as exc:
            return False, f"YAML-блок README некорректен: {exc}"
        layout = payload.get("workspace_check") if isinstance(payload, dict) else None
        expected = {"source": "raw_data", "working_data": "datasets", "results": "runs"}
        if not isinstance(layout, dict):
            return False, "В YAML-блоке отсутствует объект workspace_check"
        for key, value in expected.items():
            if layout.get(key) != value:
                return False, f"workspace_check.{key}={layout.get(key)!r}; ожидается {value!r}"
            target = _safe_project_file(project, value)
            if not target.is_dir():
                return False, f"Каталог {value}/ не создан командой deploy"
        return True, "YAML-карта совпадает со структурой созданного workspace"
    if kind == "capstone_experiment_contract":
        return _capstone_experiment_contract(check, project)
    return False, f"unsupported static kind {kind}"


def _run_function_returns(
    check: dict[str, Any], project: Path, *, timeout_sec: float,
    env_extra: dict[str, str], cancel_event: Event | None,
    output_callback: Callable[[str, str], None] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    rel = Path(str(check.get("script") or "main.py"))
    if rel.is_absolute() or ".." in rel.parts:
        return False, "unsafe script path", {"diagnostics": [{"message": "Путь скрипта проверки недопустим."}]}
    script = project / rel
    func_name = str(check.get("function") or "")
    calls = check.get("calls")
    if calls is None:
        calls = [{"args": list(check.get("args") or []), "expected": check.get("expected")}]
    request = json.dumps(calls, ensure_ascii=False)
    try:
        run = run_command(
            [sys.executable, "-m", "smartrain.services.learn.check_worker", str(script), func_name, request],
            cwd=project, timeout_sec=timeout_sec, env_extra=env_extra, cancel_event=cancel_event,
            output_callback=output_callback,
        )
    except Exception as exc:  # noqa: BLE001 - malformed learner code becomes a diagnostic
        return False, f"function worker error: {exc}", {"diagnostics": [{"message": str(exc)}]}
    if run.get("timeout") or run.get("cancelled") or not run.get("ok"):
        return False, str(run.get("error") or run.get("stderr") or "function worker failed"), run
    try:
        payload = json.loads(run.get("stdout") or "{}")
    except json.JSONDecodeError:
        return False, "invalid function worker report", {"stdout": run.get("stdout", "")[-2000:]}
    results = payload.get("results") or []
    diagnostics = []
    if payload.get("error"):
        diagnostics.append({"message": payload["error"], "traceback": payload.get("traceback", "")[-2000:]})
    if len(results) != len(calls):
        diagnostics.append({"message": "Проверочная функция не вернула результат для каждого вызова."})
    for index, (call, result) in enumerate(zip(calls, results), start=1):
        expected = call.get("expected")
        actual = result.get("value")
        if result.get("error") or actual != expected:
            diagnostics.append({"call": index, "expected": expected, "actual": actual,
                                "message": result.get("error") or f"Ожидалось {expected!r}, получено {actual!r}."})
    return not diagnostics, f"{len(results)} вызов(а/ов) проверено", {
        "diagnostics": diagnostics, "function_results": results,
        "student_output": payload.get("output", "")[-4000:],
    }


def _evaluate_quiz(check: dict[str, Any], answers: dict[str, Any] | None) -> tuple[bool, list[dict[str, Any]]]:
    submitted = answers if isinstance(answers, dict) else {}
    diagnostics = []
    for question in check.get("questions") or []:
        question_id = question["id"]
        selected = submitted.get(question_id)
        options = {item["id"]: item.get("text", "") for item in question.get("options") or []}
        reasons = {item["id"]: item.get("why", "") for item in question.get("options") or []}
        valid_selected = selected if isinstance(selected, str) else None
        unanswered = valid_selected not in options
        correct = None if unanswered else selected == question.get("correct")
        diagnostic = {
            "question_id": question_id, "prompt": question.get("prompt", ""),
            "selected": selected, "selected_text": options.get(valid_selected, ""),
            "explanation": "" if unanswered else question.get("explanation", ""), "correct": correct,
            "selected_why": reasons.get(valid_selected, "") if valid_selected else "",
            "message": "Ответьте на этот вопрос." if unanswered else (
                "Верно." if correct else "Ответ неверный."
            ),
        }
        # Do not expose the expected answer when this question was left blank.
        if not unanswered:
            diagnostic["expected_text"] = options.get(question.get("correct"), "")
        diagnostics.append(diagnostic)
    return all(item["correct"] for item in diagnostics), diagnostics


def _expect_files_ok(project: Path, patterns: list[Any]) -> tuple[bool, str]:
    for pattern in patterns:
        if not _glob_exists(project, str(pattern)):
            return False, f"missing {pattern}"
    return True, "artifacts ok"


def _execution_failure_status(run: dict[str, Any]) -> int:
    if run.get("error"):
        return STATUS_ERROR
    text = f"{run.get('stderr') or ''}\n{run.get('stdout') or ''}".casefold()
    if "modulenotfounderror" in text or "no module named" in text or "importerror" in text:
        return STATUS_ERROR
    return STATUS_FAIL


def _yolo_label_row(check: dict[str, Any], project: Path) -> tuple[bool, str]:
    """Pass when a YOLO label file holds the row for a pixel box given in the assignment."""
    rel = str(check.get("path") or "")
    path = _safe_project_file(project, rel)
    if not path.is_file():
        return False, f"нет файла разметки {rel}"
    size = float(check.get("image_size") or 0)
    x1, y1, x2, y2 = (float(value) for value in check.get("box_px") or ())
    if size <= 0 or not (x2 > x1 and y2 > y1):
        raise ValueError("yolo_label_row needs image_size and box_px = [x1, y1, x2, y2]")
    class_id = int(check.get("class_id", 0))
    expected = ((x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size)
    tolerance = float(check.get("tolerance") or 0.003)
    best: tuple[float, str] | None = None
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            return False, f"{rel}, строка {number}: нужно пять чисел — класс и четыре координаты"
        try:
            row_class = int(parts[0])
            values = tuple(float(part) for part in parts[1:])
        except ValueError:
            return False, f"{rel}, строка {number}: не удаётся прочитать числа"
        if any(not 0.0 <= value <= 1.0 for value in values):
            return False, f"{rel}, строка {number}: координаты YOLO должны быть долями от 0 до 1, а не пикселями"
        if row_class != class_id:
            continue
        error = max(abs(actual - wanted) for actual, wanted in zip(values, expected))
        if best is None or error < best[0]:
            labels = ("x_center", "y_center", "width", "height")
            worst = max(range(4), key=lambda index: abs(values[index] - expected[index]))
            best = (error, labels[worst])
    if best is None:
        return False, f"в {rel} нет строки класса {class_id}"
    if best[0] <= tolerance:
        return True, f"строка класса {class_id} совпадает с рамкой (отклонение {best[0]:.4f})"
    return False, (f"строка класса {class_id} не совпадает с рамкой: сильнее всего ошибка в {best[1]} "
                   f"(отклонение {best[0]:.4f}, допустимо {tolerance})")


def _validate_readme(project: Path, check: dict[str, Any]) -> tuple[bool, str]:
    path = project / str(check.get("readme") or "README.md")
    if not path.is_file():
        return False, f"{path.name} missing"
    text = path.read_text(encoding="utf-8").strip()
    if len(text) < int(check.get("min_readme_chars") or 40):
        return False, f"{path.name} needs more meaningful content"
    for title in check.get("readme_sections") or []:
        match = re.search(
            rf"(?ms)^##\s+{re.escape(str(title))}\s*$\n(.*?)(?=^##\s+|\Z)", text
        )
        if not match:
            return False, f"README section missing: {title}"
        body = match.group(1).strip()
        if len(body) < 30 or re.search(r"\[[^]]+\]|TODO|TBD|placeholder", body, re.IGNORECASE):
            return False, f"README section needs a meaningful description: {title}"
    return True, "README sections are filled"


def _capstone_experiment_contract(check: dict[str, Any], project: Path) -> tuple[bool, str]:
    readme_rel = str(check.get("readme") or "README.md")
    readme = _safe_project_file(project, readme_rel)
    if not readme.is_file():
        return False, f"Не найден {readme_rel}"
    text = readme.read_text(encoding="utf-8", errors="replace")
    experiment = None
    yaml_blocks = re.finditer(r"(?ms)^```ya?ml\s*\n(.*?)^```\s*$", text)
    for block in yaml_blocks:
        try:
            payload = yaml.safe_load(block.group(1))
        except yaml.YAMLError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("experiment"), dict):
            experiment = payload["experiment"]
            break
    if experiment is None:
        return False, f"В {readme_rel} добавьте YAML-блок experiment с фактическими параметрами запуска"

    def relative_file(value: Any, label: str) -> tuple[Path | None, str | None]:
        if not isinstance(value, str) or not value.strip():
            return None, f"experiment.{label}: укажите относительный путь внутри текущего проекта"
        normalized = value.replace("\\", "/")
        path = Path(normalized)
        if path.is_absolute() or ".." in normalized.split("/") or ":" in normalized:
            return None, f"experiment.{label}={value!r}: внешние пути и '..' запрещены"
        try:
            return _safe_project_file(project, normalized), None
        except ValueError as exc:
            return None, f"experiment.{label}: {exc}"

    run_rel = experiment.get("run")
    run_path, error = relative_file(run_rel, "run")
    if error:
        return False, error
    if not run_path.is_dir():
        return False, f"experiment.run={run_rel!r}: каталог запуска не найден"
    expected_run = str(check.get("run") or "runs/detect/capstone").replace("\\", "/")
    if str(run_rel).replace("\\", "/").rstrip("/") != expected_run.rstrip("/"):
        return False, f"experiment.run={run_rel!r}; для этого задания ожидается {expected_run!r}"

    args_rel = f"{expected_run}/args.yaml"
    args_path = _safe_project_file(project, args_rel)
    if not args_path.is_file():
        return False, f"Не найден {args_rel}; сначала выполните обучение"
    try:
        args = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return False, f"{args_rel} не читается: {exc}"
    if not isinstance(args, dict):
        return False, f"{args_rel} должен содержать объект параметров"
    for key in ("imgsz", "epochs"):
        submitted = experiment.get(key)
        actual = args.get(key)
        if isinstance(submitted, bool) or not isinstance(submitted, int):
            return False, f"experiment.{key} должен быть целым числом из {args_rel}"
        if submitted != actual:
            return False, f"experiment.{key}={submitted}; в {args_rel} записано {actual!r}"

    weights_rel = str(check.get("weights") or f"{expected_run}/weights/best.pt")
    weights_path, error = relative_file(experiment.get("weights"), "weights")
    if error:
        return False, error
    if str(experiment.get("weights")).replace("\\", "/") != weights_rel:
        return False, f"experiment.weights должен указывать на checkpoint этого run: {weights_rel}"
    if not weights_path.is_file() or run_path.resolve() not in weights_path.resolve().parents:
        return False, f"Checkpoint {experiment.get('weights')!r} отсутствует в указанном run"

    metric = experiment.get("metric")
    if not isinstance(metric, dict):
        return False, "В experiment.metric укажите name, source и value"
    metric_name = metric.get("name")
    source = metric.get("source")
    expected_source = str(check.get("metrics_source") or f"{expected_run}/results.csv:last")
    if not isinstance(metric_name, str) or not metric_name.strip():
        return False, "experiment.metric.name должен совпадать с именем столбца results.csv"
    if source != expected_source:
        return False, f"experiment.metric.source={source!r}; ожидается {expected_source!r}"
    csv_rel = expected_source.removesuffix(":last")
    csv_path, error = relative_file(csv_rel, "metric.source")
    if error:
        return False, error
    if not csv_path.is_file():
        return False, f"Не найден {csv_rel} для проверки метрики"
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            columns = reader.fieldnames or []
    except (OSError, csv.Error, UnicodeError) as exc:
        return False, f"Не удалось прочитать {csv_rel}: {exc}"
    if not rows or metric_name not in columns:
        return False, f"{csv_rel} не содержит строк метрик или столбца {metric_name!r}"
    actual_value = _number_or_none(rows[-1].get(metric_name))
    submitted_value = _number_or_none(metric.get("value"))
    if actual_value is None or submitted_value is None:
        return False, f"experiment.metric.value и значение {metric_name} в последней строке должны быть конечными числами"
    tolerance = float(check.get("metric_abs_tolerance", 0.0005))
    if abs(submitted_value - actual_value) > tolerance:
        return False, (f"experiment.metric.value={submitted_value:g}; последняя строка {csv_rel} содержит "
                       f"{metric_name}={actual_value:g} (допуск {tolerance:g})")
    return True, (f"README согласован с {args_rel}, {weights_rel} и {metric_name}={actual_value:g} "
                  f"из последней строки {csv_rel}")


def _number_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def check_task(
    task_id: str,
    project_dir: Path | str,
    *,
    device: str | None = None,
    timeout_sec: float | None = None,
    record_workdir: bool = False,
    answers: dict[str, Any] | None = None,
    workdir: Path | str | None = None,
    learn_root: Path | str | None = None,
    clean_paths: list[str] | tuple[str, ...] = (),
    cancel_event: Event | None = None,
    output_callback: Callable[[str, str], None] | None = None,
    project_dirname: str = "project",
) -> dict[str, Any]:
    checks = load_checks()
    if task_id not in checks:
        return {
            "task_id": task_id,
            "status": STATUS_ERROR,
            "ok": False,
            "skipped": False,
            "detail": f"unknown task {task_id}",
            "device": None,
        }
    check = checks[task_id]
    resolved = resolve_learn_device(device, check=check)
    execution_profile = resolve_execution_profile(device=resolved, profile=profile_id_for_device(resolved))
    execution_config = get_execution_profile(device=resolved, profile=execution_profile)
    skip, skip_reason = should_skip_cuda_check(check, resolved)
    if skip:
        return {
            "task_id": task_id,
            "check_version": int(check.get("version", 1)),
            "status": STATUS_SKIPPED,
            "ok": True,
            "skipped": True,
            "detail": skip_reason,
            "device": resolved,
            "execution_profile": execution_profile,
            "success": check.get("success"),
        }

    if check["kind"] == "quiz":
        ok, diagnostics = _evaluate_quiz(check, answers)
        status = STATUS_OK if ok else STATUS_FAIL
        result = _result(task_id, check, resolved, status, ok,
                         str(check.get("success") or "Проверка пройдена.") if ok
                         else f"Ответы проверены: верных {sum(bool(item['correct']) for item in diagnostics)} из {len(diagnostics)}.",
                         {"stdout": "", "stderr": "", "exit_code": 0 if ok else 1}, None)
        result["diagnostics"] = diagnostics
        return result

    project = Path(project_dir).resolve()
    kind = check["kind"]
    timeout = float(timeout_sec if timeout_sec is not None else check.get("timeout_sec") or 120)
    persistent_workdir = workdir is not None
    work: Path | None = None
    report: dict[str, Any] = {
        "stdout": "",
        "stderr": "",
        "exit_code": None,
        "learn_execution": {
            "id": execution_profile,
            "device": resolved,
            "epochs": int(execution_config["epochs"]),
            "train_images": int(execution_config["train_images"]),
            "profile_version": 1,
        },
    }
    try:
        work = copy_project(project, Path(workdir) if workdir is not None else None,
                            clean_paths=clean_paths, project_dirname=project_dirname)
        _rebase_project_paths(project, work)
        env_extra = {
            "SMART_TRAIN_LEARN_DEVICE": resolved,
            PROFILE_ENV: execution_profile,
            "SMART_TRAIN_WORKSPACE": str(work),
            "SMART_TRAIN_FORCE_NON_INTERACTIVE": "1",
        }
        if learn_root is not None:
            env_extra["SMART_TRAIN_LEARN_ROOT"] = str(Path(learn_root).resolve())

        if kind in {
            "file_exists",
            "path_glob",
            "yaml_key_equals",
            "json_path_exists",
            "json_path_equals",
            "dataset_valid",
            "dataset_config_valid",
            "project_review",
            "yaml_path_equals",
            "text_file_matches",
            "files_count_gte",
        }:
            ok, detail = _evaluate_static(check, work, report)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report, work if record_workdir else None)

        if kind == "function_returns":
            ok, detail, extra = _run_function_returns(
                check, work, timeout_sec=timeout, env_extra=env_extra,
                cancel_event=cancel_event, output_callback=output_callback,
            )
            report.update(extra)
            if extra.get("cancelled"):
                return _result(task_id, check, resolved, STATUS_SKIPPED, False, detail, report,
                               work if record_workdir else None)
            if extra.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, detail, report,
                               work if record_workdir else None)
            status = STATUS_OK if ok else (
                STATUS_ERROR if "ModuleNotFoundError" in detail or "No module named" in detail else STATUS_FAIL
            )
            result = _result(task_id, check, resolved, status, ok, detail, report,
                             work if record_workdir else None)
            result["diagnostics"] = extra.get("diagnostics", [])
            return result

        if kind == "cli_workspace_layout":
            argv = [str(x) for x in (check.get("argv") or [])]
            if not argv:
                return _result(task_id, check, resolved, STATUS_ERROR, False, "argv missing", report, None)
            run = run_command([sys.executable, "-m", "smartrain", *argv], cwd=work,
                              timeout_sec=timeout, env_extra=env_extra, cancel_event=cancel_event,
                              output_callback=output_callback)
            report.update(run)
            if run.get("cancelled"):
                return _result(task_id, check, resolved, STATUS_SKIPPED, False, "Проверка отменена.", report,
                               work if record_workdir else None)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report,
                               work if record_workdir else None)
            if not run.get("ok"):
                detail = (run.get("stderr") or run.get("stdout") or "deploy завершился с ошибкой")[-1000:]
                return _result(task_id, check, resolved, _execution_failure_status(run), False, detail, report,
                               work if record_workdir else None)
            ok, detail = _evaluate_static({**check, "kind": "workspace_layout_contract"}, work, report)
            return _result(task_id, check, resolved, STATUS_OK if ok else STATUS_FAIL, ok, detail, report,
                           work if record_workdir else None)

        if kind in {"stdout_contains", "stdout_equals", "script_stdout_number_gte"}:
            script = work / str(check.get("script") or "main.py")
            extra_args = [str(x) for x in (check.get("script_args") or [])]
            run = run_python_script(script, cwd=work, timeout_sec=timeout, env_extra=env_extra,
                                   extra_args=extra_args,
                                   cancel_event=cancel_event, output_callback=output_callback)
            report.update(run)
            if run.get("cancelled"):
                return _result(task_id, check, resolved, STATUS_SKIPPED, False, "Проверка отменена.", report,
                               work if record_workdir else None)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report,
                               work if record_workdir else None)
            if not run.get("ok"):
                detail = (run.get("stderr") or run.get("stdout") or "script failed")[-1000:]
                return _result(task_id, check, resolved, _execution_failure_status(run), False, detail, report,
                               work if record_workdir else None)
            if kind == "script_stdout_number_gte":
                required_text = str(check.get("required_stdout") or "")
                if required_text and required_text not in (run.get("stdout") or ""):
                    return _result(task_id, check, resolved, STATUS_FAIL, False,
                                   f"В выводе отсутствует подтверждение параметра {required_text!r}", report,
                                   work if record_workdir else None)
                prefix = str(check.get("prefix") or "")
                match = re.search(re.escape(prefix) + _NUMBER, run.get("stdout") or "")
                if not match:
                    return _result(task_id, check, resolved, STATUS_FAIL, False,
                                   f"В выводе нет числового значения после {prefix!r}", report,
                                   work if record_workdir else None)
                value = float(match.group(1))
                minimum = float(check.get("minimum", 0.0))
                ok = math.isfinite(value) and value >= minimum
                detail = f"{prefix}{value:g}; ожидается конечное число ≥ {minimum:g}"
                return _result(task_id, check, resolved, STATUS_OK if ok else STATUS_FAIL, ok,
                               detail, report, work if record_workdir else None)
            ok, detail = _evaluate_static(check, work, report)
            status = STATUS_OK if ok else STATUS_FAIL
            return _result(task_id, check, resolved, status, ok, detail, report,
                           work if record_workdir else None)

        if kind in {"cli_exit_code", "cli_stdout_contains"}:
            argv = [str(x) for x in (check.get("argv") or [])]
            if not argv:
                return _result(task_id, check, resolved, STATUS_ERROR, False, "argv missing", report, None)
            cmd = [sys.executable, "-m", "smartrain", *argv]
            run = run_command(cmd, cwd=work, timeout_sec=timeout, env_extra=env_extra,
                              cancel_event=cancel_event, output_callback=output_callback)
            report.update(run)
            if run.get("cancelled"):
                return _result(task_id, check, resolved, STATUS_SKIPPED, False, "Проверка отменена.", report,
                               work if record_workdir else None)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report,
                               work if record_workdir else None)
            if kind == "cli_exit_code":
                expected = int(check.get("expected_exit") or 0)
                ok = int(run.get("exit_code") or 0) == expected
                detail = f"exit={run.get('exit_code')}"
            else:
                needle = str(check.get("expected") or "")
                ok = bool(run.get("ok")) and (
                    needle in (run.get("stdout") or "") or needle in (run.get("stderr") or "")
                )
                detail = "stdout matched" if ok else f"missing {needle!r}"
            # optional artifacts after CLI
            if ok and check.get("expect_files"):
                ok2, detail2 = _expect_files_ok(work, list(check.get("expect_files") or []))
                ok = ok and ok2
                detail = detail2 if not ok2 else detail
            status = STATUS_OK if ok else (
                _execution_failure_status(run) if not run.get("ok") else STATUS_FAIL
            )
            return _result(task_id, check, resolved, status, ok, detail, report,
                           work if record_workdir else None)

        if kind in {"script_and_artifacts", "metrics_threshold"}:
            if check.get("readme"):
                ok, detail = _validate_readme(work, check)
                if not ok:
                    return _result(task_id, check, resolved, STATUS_FAIL, False, detail, report,
                                   work if record_workdir else None)
            script_name = str(check.get("script") or "train.py")
            script = work / script_name
            if not script.is_file():
                return _result(task_id, check, resolved, STATUS_FAIL, False, f"missing {script_name}", report, None)
            extra_args = [str(x) for x in (check.get("script_args") or [])]
            run = run_python_script(
                script,
                cwd=work,
                timeout_sec=timeout,
                env_extra=env_extra,
                extra_args=extra_args,
                cancel_event=cancel_event,
                output_callback=output_callback,
            )
            report.update(run)
            if run.get("cancelled"):
                return _result(task_id, check, resolved, STATUS_SKIPPED, False, "Проверка отменена.", report,
                               work if record_workdir else None)
            if run.get("timeout"):
                return _result(task_id, check, resolved, STATUS_TIMEOUT, False, run["error"], report,
                               work if record_workdir else None)
            if not run.get("ok"):
                detail = (run.get("stderr") or run.get("stdout") or "script failed")[-500:]
                return _result(task_id, check, resolved, _execution_failure_status(run), False, detail, report,
                               work if record_workdir else None)
            ok = True
            detail = ""
            for condition in check.get("conditions") or []:
                condition_ok, condition_detail = _evaluate_static(condition, work, report)
                if not condition_ok:
                    ok, detail = False, condition_detail
                    break
                detail = condition_detail
            if ok:
                files_ok, files_detail = _expect_files_ok(work, list(check.get("expect_files") or []))
                if not files_ok:
                    ok, detail = False, files_detail
                elif not detail:
                    detail = files_detail
            if ok and kind == "metrics_threshold":
                metrics_glob = str(check.get("metrics_glob") or "runs/**/results.csv")
                matched = list(work.glob(metrics_glob))
                if not matched:
                    ok, detail = False, f"metrics file not found: {metrics_glob}"
                else:
                    metric_path = matched[0]
                    metric_column = str(check.get("metric_column") or "")
                    minimum = float(check.get("min_map", 0.0))
                    try:
                        with metric_path.open(encoding="utf-8-sig", newline="") as stream:
                            rows = list(csv.DictReader(stream))
                        if not rows:
                            raise ValueError("CSV has no metric rows")
                        columns = list(rows[-1])
                        if not metric_column:
                            metric_column = next(
                                (column for column in columns if "map50" in column.casefold()), ""
                            )
                        if not metric_column or metric_column not in rows[-1]:
                            raise ValueError("numeric mAP50 column is missing")
                        value = float(rows[-1][metric_column])
                        if not math.isfinite(value):
                            raise ValueError("metric is not finite")
                        ok = value >= minimum
                        detail = f"{metric_column}={value:g}; minimum={minimum:g}"
                    except (OSError, csv.Error, ValueError, TypeError) as exc:
                        ok, detail = False, f"cannot read numeric validation metric: {exc}"
            status = STATUS_OK if ok else (_execution_failure_status(run) if not run.get("ok") else STATUS_FAIL)
            return _result(task_id, check, resolved, status, ok, detail, report,
                           work if record_workdir else None)

        return _result(task_id, check, resolved, STATUS_ERROR, False, f"unknown kind {kind}", report, None)
    except Exception as exc:  # noqa: BLE001 - malformed learner input is a diagnostic result
        return _result(task_id, check, resolved, STATUS_ERROR, False,
                       f"Ошибка проверки: {type(exc).__name__}: {exc}", report,
                       work if record_workdir else None)
    finally:
        if not persistent_workdir and work is not None:
            cleanup_dir(work)


def _rebase_project_paths(source: Path, destination: Path) -> None:
    """Rebase internal absolute YOLO dataset paths into the check copy."""
    source_root = source.resolve()
    destination_root = destination.resolve()
    for yaml_path in destination.rglob("data.yaml"):
        try:
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            if not isinstance(data, dict):
                continue
            changed = False
            for key in ("path", "train", "val", "test"):
                configured = data.get(key)
                if not isinstance(configured, str) or not configured.strip():
                    continue
                absolute = Path(configured)
                if not absolute.is_absolute():
                    continue
                try:
                    inside = absolute.resolve().relative_to(source_root)
                except ValueError as exc:
                    raise ValueError(f"{yaml_path.name}: путь {key} выходит за пределы проекта") from exc
                data[key] = (destination_root / inside).as_posix()
                changed = True
            if changed:
                yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        except (OSError, yaml.YAMLError):
            continue


def _result(
    task_id: str,
    check: dict[str, Any],
    device: str,
    status: int,
    ok: bool,
    detail: str,
    report: dict[str, Any],
    workdir: Path | None,
) -> dict[str, Any]:
    from smartrain.services.learn.execution_profile import resolve_execution_profile

    out = {
        "task_id": task_id,
        "check_version": int(check.get("version", 1)),
        "kind": check.get("kind"),
        "status": status,
        "ok": bool(ok) and status == STATUS_OK,
        "skipped": status == STATUS_SKIPPED,
        "detail": detail,
        "message": detail,
        "diagnostics": [] if ok or status == STATUS_SKIPPED else [{"message": detail}],
        "device": device,
        "execution_profile": resolve_execution_profile(device=device, profile=profile_id_for_device(device)),
        "success": check.get("success") if status == STATUS_OK else None,
        "stdout_tail": (report.get("stdout") or "")[-1000:],
        "stderr_tail": (report.get("stderr") or "")[-1000:],
        "exit_code": report.get("exit_code"),
        "log_truncated": report.get("log_truncated", False),
    }
    if workdir is not None:
        out["workdir"] = str(workdir)
    return out
