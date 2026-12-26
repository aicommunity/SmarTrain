"""Course-specific artifact contracts, independent of job execution and HTTP."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from smartrain.services.learn.execution_profile import execution_profile as get_execution_profile
from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction, manifest_glob


def _glob_exists(root: Path, pattern: str) -> bool:
    return bool(_glob_paths(root, pattern))


def _glob_paths(root: Path, pattern: str) -> list[Path]:
    direct = root / pattern
    candidates = [direct] if direct.exists() else manifest_glob(root, pattern)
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
    last_epoch = bool(check.get("last_epoch"))
    metric_name = ("train_last_metrics" if last_epoch else "train_best_metrics") + "/mAP50-95(B)"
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
            for row in (result_rows[-1:] if last_epoch else result_rows):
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
        return False, f"analysis_run_unknown — в {answer_rel} выберите run_id из analytics/comparison_runs.json"
    if answer.get("imgsz") != selected:
        return False, f"В {answer_rel} imgsz должен совпадать с выбранным запуском ({selected})"
    if answer.get("metric_name") != metric_name:
        return False, f"В {answer_rel} выберите метрику {metric_name}"
    if answer.get("metric_source") != metric_source:
        return False, f"В {answer_rel} укажите источник {metric_source}"
    try:
        answer_metric = float(str(answer.get("metric_value")))
    except (TypeError, ValueError):
        return False, f"В {answer_rel} metric_value должен быть числом из таблицы"
    expected_metric = runs_by_size[selected]["metric"]
    if not math.isfinite(answer_metric) or not math.isclose(answer_metric, expected_metric, rel_tol=0.0, abs_tol=1e-6):
        return False, f"analysis_metric_mismatch — в {answer_rel} metric_value не совпадает со строкой выбранного run ({expected_metric:g})"
    if answer_metric < max(data["metric"] for data in runs_by_size.values()) - 1e-6:
        return False, f"analysis_not_best — выберите запуск с максимальным {metric_name}; при равенстве допустим любой"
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
    if not isinstance(active, dict) or active.get("id") not in {"cpu", "cpu_train", "cuda"}:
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

    if check.get("allow_selected_checkpoint") and (project / "inputs/checkpoint.json").is_file():
        from smartrain.services.learn.lesson_inputs import selected_checkpoint
        try:
            selected_checkpoint(project, project / "missing.pt")
        except (OSError, ValueError) as exc:
            return False, str(exc)
        return True, "Оценка использует явно выбранный checkpoint; обучение относится к исходному заданию"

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
        if profile_id == "cpu_train":
            if args_data.get("batch") != expected["batch"] or Path(str(args_data.get("model"))).name != expected["start"]:
                return False, "Проверьте batch=4 и стартовую модель learn.pt. Для прежнего шаблона создайте новую попытку."
        actual_device = args_data.get("device")
        actual_device_text = "" if actual_device is None else str(actual_device)
        if actual_device_text.casefold() != device.casefold():
            return False, (f"{args_path.relative_to(project).as_posix()}: device={actual_device!r}; "
                           f"задание выполнялось на {device!r}")
    return True, (f"Устройство {device} · кадров train — {expected['train_images']} · "
                  f"эпох — {expected['epochs']}")


def _knob_runs_contract(check: dict[str, Any], project: Path, run_context: dict[str, Any]) -> tuple[bool, str]:
    expected_sizes = [int(v) for v in check["expected_sizes"]]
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
    profile = get_execution_profile(profile=active_profile, validate_device=False)
    batch = int(profile.get("batch", check.get("expected_batch", 1)))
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
        if float(args_data.get("batch") or 0) != batch:
            return False, f"{name}/args.yaml: batch={args_data.get('batch')!r}; ожидалось {batch}"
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
            elapsed = float(str(report_run.get("time_s")))
            reported_metric = float(str((report_run.get("metrics") or {}).get("mAP50(B)")))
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
    labels_found = []
    added = 0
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
            labels_found.append((row_class, values))
            continue
        added += 1
        error = max(abs(actual - wanted) for actual, wanted in zip(values, expected))
        if best is None or error < best[0]:
            labels = ("x_center", "y_center", "width", "height")
            worst = max(range(4), key=lambda index: abs(values[index] - expected[index]))
            best = (error, labels[worst])
    if best is None:
        return False, f"в {rel} нет строки класса {class_id}"
    if "original_test_frame" in check:
        from .demo_dataset import render_scene

        if added != 1:
            return False, f"В {rel} жилет размечен несколько раз. Оставьте одну строку класса {class_id}."
        _, boxes = render_scene(check["original_test_frame"], split="test")
        for ident, (left, top, right, bottom) in boxes:
            if ident == class_id:
                continue
            target = ((left + right) / (2 * size), (top + bottom) / (2 * size),
                      (right - left) / size, (bottom - top) / size)
            match = next((i for i, (other, coords) in enumerate(labels_found)
                          if other == ident and all(abs(a - b) <= tolerance for a, b in zip(coords, target))), None)
            if match is None:
                return False, f"В {rel} потеряна или изменена исходная рамка каски. Верните её строку."
            labels_found.pop(match)
        if labels_found:
            return False, f"В {rel} есть лишняя или повторная рамка. Сохраните исходные каски и один жилет."
    if best[0] <= tolerance:
        return True, f"строка класса {class_id} совпадает с рамкой (отклонение {best[0]:.4f})"
    return False, (f"строка класса {class_id} не совпадает с рамкой: сильнее всего ошибка в {best[1]} "
                   f"(отклонение {best[0]:.4f}, допустимо {tolerance})")


def _validate_readme(project: Path, check: dict[str, Any]) -> tuple[bool, str]:
    path = project / str(check.get("readme") or "README.md")
    if not path.is_file():
        return False, f"{path.name} missing"
    text = path.read_text(encoding="utf-8").strip()
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    text = re.sub(r"(?ms)^```ya?ml[^\n]*\n.*?^```[ \t]*$", "", text)
    sections = check.get("readme_sections") or []
    total = 0 if sections else len(text.strip())
    for title in sections:
        match = re.search(
            rf"(?ms)^##\s+{re.escape(str(title))}\s*$\n(.*?)(?=^##\s+|\Z)", text
        )
        if not match:
            return False, f"В README отсутствует раздел «{title}»."
        body = re.sub(r"!?\[([^\]\n]+)\]\([^\n)]*\)", r"\1", match.group(1)).strip()
        if not body or re.search(r"(?im)^\s*\[.+?\]\s*$|\b(?:TODO|TBD|placeholder)\b", body):
            return False, f"Заполните раздел README «{title}» своим текстом."
        total += len(body)
    minimum = int(check.get("min_readme_chars") or 40)
    if total < minimum:
        return False, f"В разделах README {total} символов авторского текста. Требуется не менее {minimum}."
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
    assert run_path is not None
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
    assert weights_path is not None
    if not weights_path.is_file() or run_path.resolve() not in weights_path.resolve().parents:
        return False, f"Checkpoint {experiment.get('weights')!r} отсутствует в указанном run"

    metric = experiment.get("metric")
    if not isinstance(metric, dict):
        return False, "В experiment.metric укажите name, source и value"
    metric_name = metric.get("name")
    source = metric.get("source")
    expected_source = str(check.get("metrics_source") or f"{expected_run}/results.csv:last")
    if metric_name != "metrics/mAP50(B)":
        return False, "В experiment.metric.name укажите метрику качества metrics/mAP50(B) из results.csv."
    if source != expected_source:
        return False, f"experiment.metric.source={source!r}; ожидается {expected_source!r}"
    csv_rel = expected_source.removesuffix(":last")
    csv_path, error = relative_file(csv_rel, "metric.source")
    if error:
        return False, error
    assert csv_path is not None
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
    if (actual_value is None or submitted_value is None or isinstance(metric.get("value"), bool)
            or not 0 <= submitted_value <= 1 or not 0 <= actual_value <= 1):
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

