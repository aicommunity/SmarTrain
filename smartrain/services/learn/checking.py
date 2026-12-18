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
from smartrain.services.learn.course_contracts import (
    _analysis_comparison_contract as _analysis_comparison_contract,
)
from smartrain.services.learn.course_contracts import (
    _capstone_experiment_contract as _capstone_experiment_contract,
)
from smartrain.services.learn.course_contracts import (
    _dataset_config_valid as _dataset_config_valid,
)
from smartrain.services.learn.course_contracts import (
    _dataset_valid as _dataset_valid,
)
from smartrain.services.learn.course_contracts import (
    _file_sha256 as _file_sha256,
)
from smartrain.services.learn.course_contracts import (
    _glob_exists as _glob_exists,
)
from smartrain.services.learn.course_contracts import (
    _glob_paths as _glob_paths,
)
from smartrain.services.learn.course_contracts import (
    _json_path_get as _json_path_get,
)
from smartrain.services.learn.course_contracts import (
    _knob_runs_contract as _knob_runs_contract,
)
from smartrain.services.learn.course_contracts import (
    _learn_execution_profile_contract as _learn_execution_profile_contract,
)
from smartrain.services.learn.course_contracts import (
    _number_or_none as _number_or_none,
)
from smartrain.services.learn.course_contracts import (
    _read_json as _read_json,
)
from smartrain.services.learn.course_contracts import (
    _registry_promotion_contract as _registry_promotion_contract,
)
from smartrain.services.learn.course_contracts import (
    _safe_project_file as _safe_project_file,
)
from smartrain.services.learn.course_contracts import (
    _tested_run_contract as _tested_run_contract,
)
from smartrain.services.learn.course_contracts import (
    _validate_readme as _validate_readme,
)
from smartrain.services.learn.course_contracts import (
    _yolo_label_row as _yolo_label_row,
)
from smartrain.services.learn.device_policy import resolve_learn_device, should_skip_cuda_check
from smartrain.services.learn.execution_profile import (
    PROFILE_ENV,
    profile_id_for_device,
    resolve_execution_profile,
)
from smartrain.services.learn.execution_profile import execution_profile as get_execution_profile
from smartrain.services.learn.model_validation import verify as verify_model
from smartrain.services.learn.runner import cleanup_dir, copy_project, run_command, run_python_script

# exit semantics: 0 ok, 1 fail, 2 error, 3 timeout, 4 skipped
STATUS_OK = 0
STATUS_FAIL = 1
STATUS_ERROR = 2
STATUS_TIMEOUT = 3
STATUS_SKIPPED = 4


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
        return ok, f"{key}={actual!r}" if ok else f"В {rel} укажите {key}={expected!r}. Сейчас {actual!r}"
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
            configured_conf = None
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
            if configured_conf != expected_conf:
                return False, f"default параметра --conf в predict.py={configured_conf!r}; ожидается {expected_conf:g}"
            for group in (baseline, selected, reference):
                output_dir = _safe_project_file(project, str(group.get("output_dir") or ""))
                saved = [path for path in output_dir.glob("*") if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}] if output_dir.is_dir() else []
                if len(saved) < len(expected_frames):
                    return False, f"{output_dir.name}: сохранены не все изображения predict"
            return verify_model("predict", project, {"weights": str(checkpoint), "images": str(project / "dataset/test/images"),
                                "report": str(report_path), "device": str(report.get("learn_execution", {}).get("device") or "cpu")}, report)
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
            if (project / "inputs/checkpoint.json").is_file():
                from smartrain.services.learn.lesson_inputs import selected_checkpoint

                if _file_sha256(selected_checkpoint(project, weights)) != _file_sha256(weights):
                    return False, "Экспорт выполнен с другими весами. Выберите checkpoint заново."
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
            return verify_model("onnx", project, {"weights": str(weights), "onnx": str(onnx_path),
                                "images": str(frames_dir), "imgsz": imgsz, "rtol": 1e-3, "atol": 1e-4,
                                "claimed_report": str(report_path)}, report)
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
        expected = int(str(check.get("expected")))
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
        if "analysis_pair" in report:
            from smartrain.services.learn.training_inputs import analysis_pair

            try:
                if report["analysis_pair"] != analysis_pair(project, project):
                    raise ValueError("Изменились запуски или их входные файлы")
            except (OSError, ValueError, TypeError) as exc:
                return False, f"analysis_runs_incompatible — {exc}. Повторите «Запустить»."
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
                        coordinates = (round(float(fields[1]), 6), round(float(fields[2]), 6),
                                       round(float(fields[3]), 6), round(float(fields[4]), 6))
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
        details = []
        for path in _glob_paths(project, pattern):
            if not path.is_file() or path.stat().st_size < 1024 or not zipfile.is_zipfile(path):
                continue
            ok, detail = verify_model("checkpoint", project, {"weights": str(path)}, report)
            if ok:
                return True, detail
            details.append(detail)
        return False, "; ".join(details) or f"no valid Torch checkpoint matched {pattern}"
    if kind == "onnx_model_valid":
        pattern = str(check.get("pattern") or check.get("path") or "**/*.onnx")
        candidates = [path for path in _glob_paths(project, pattern) if path.is_file()]
        if not candidates:
            return False, f"no ONNX file matched {pattern}"
        details = []
        for path in candidates:
            ok, detail = verify_model("onnx_structure", project, {"onnx": str(path)}, report)
            if ok:
                return True, detail
            details.append(detail)
        return False, "; ".join(details)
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
        hints = {item["id"]: item.get("hint", "") for item in question.get("options") or []}
        valid_selected = selected if isinstance(selected, str) else None
        unanswered = valid_selected not in options
        correct = None if unanswered else selected == question.get("correct")
        diagnostic = {
            "question_id": question_id, "prompt": question.get("prompt", ""),
            "selected": selected, "selected_text": options.get(valid_selected, ""),
            "correct": correct,
            "message": "Ответьте на этот вопрос." if unanswered else (
                "Верно." if correct else "Ответ неверный."
            ),
        }
        if correct:
            diagnostic["explanation"] = question.get("explanation", "")
        elif not unanswered:
            diagnostic["hint"] = hints.get(valid_selected) or "Вернитесь к примеру в уроке."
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
    include_patterns: list[str] | None = None,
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
    execution_profile = resolve_execution_profile(device=resolved, profile=profile_id_for_device(resolved, task_id))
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
        "cancel_event": cancel_event,
        "output_callback": output_callback,
        "learn_execution": {
            "id": execution_profile,
            "device": resolved,
            "epochs": int(execution_config["epochs"]),
            "train_images": int(execution_config["train_images"]),
            "profile_version": execution_config.get("profile_version", 1),
        },
    }
    try:
        work = copy_project(project, Path(workdir) if workdir is not None else None,
                            clean_paths=clean_paths, project_dirname=project_dirname, include_patterns=include_patterns)
        _rebase_project_paths(project, work)
        if task_id.startswith("st_05_analyze_"):
            from smartrain.services.learn.training_inputs import analysis_pair

            try:
                pair = analysis_pair(Path(project), work)
            except (OSError, ValueError, TypeError) as exc:
                code = "analysis_runs_missing" if isinstance(exc, FileNotFoundError) else "analysis_runs_incompatible"
                report["code"] = code
                return _result(task_id, check, resolved, STATUS_FAIL, False,
                               "Сначала нажмите «Запустить», чтобы подготовить совместимую пару 64/96. "
                               f"Проверьте analytics/comparison_runs.json. {exc}", report, work)
            report["analysis_pair"] = pair
            if output_callback:
                output_callback("stdout", "Сверяем таблицу с сохранённой парой 64/96 без обучения.\n")
        env_extra = {
            "SMART_TRAIN_LEARN_DEVICE": resolved,
            PROFILE_ENV: execution_profile,
            "SMART_TRAIN_FORCE_RETRAIN": "0",
            "SMART_TRAIN_LEARN_SOURCE": f"{task_id} / {work.parent.name}",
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
                if task_id.startswith("ult_05_export_") and ".[learn-export]" in detail:
                    from smartrain.services.learn.export_dependencies import export_advice
                    detail = "Для экспорта нужны onnx и onnxruntime. " + export_advice()
                return _result(task_id, check, resolved, _execution_failure_status(run), False, detail, report,
                               work if record_workdir else None)
            ok = True
            detail = ""
            for condition in check.get("conditions") or []:
                condition_ok, condition_detail = _evaluate_static(condition, work, report)
                if report.get("validation_status") in {STATUS_TIMEOUT, STATUS_SKIPPED}:
                    return _result(task_id, check, resolved, report["validation_status"], False, condition_detail,
                                   report, work if record_workdir else None)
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

    code = report.get("code")
    if detail.startswith("analysis_") and " — " in detail:
        code, detail = detail.split(" — ", 1)
    out = {
        "code": code,
        "analysis_pair": report.get("analysis_pair"),
        "reused_inputs": [line for line in (report.get("stdout") or "").splitlines()
                          if line.startswith("LEARN_REUSE_")],
        "task_id": task_id,
        "check_version": int(check.get("version", 1)),
        "kind": check.get("kind"),
        "status": status,
        "ok": bool(ok) and status == STATUS_OK,
        "skipped": status == STATUS_SKIPPED,
        "detail": detail,
        "message": detail,
        "diagnostics": [] if ok or status == STATUS_SKIPPED else [{"message": detail, "code": code}],
        "device": device,
        "execution_profile": resolve_execution_profile(device=device, profile=profile_id_for_device(device, task_id)),
        "success": check.get("success") if status == STATUS_OK else None,
        "stdout_tail": (report.get("stdout") or "")[-1000:],
        "stderr_tail": (report.get("stderr") or "")[-1000:],
        "independent_validations": report.get("independent_validations", []),
        "exit_code": report.get("exit_code"),
        "log_truncated": report.get("log_truncated", False),
    }
    if workdir is not None:
        out["workdir"] = str(workdir)
    return out
