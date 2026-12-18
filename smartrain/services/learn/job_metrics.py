"""Persist safe, comparable metric summaries for completed Learn jobs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from smartrain.services.learn.safe_paths import has_link_component, is_link_or_junction

_MAX_CSV_BYTES = 16 * 1024 * 1024
_MAX_CSV_ROWS = 10000


def _number(value: Any) -> int | float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return int(parsed) if parsed.is_integer() else parsed


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items() if isinstance(key, (str, int))}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return str(value)


def _small_regular_file(path: Path, limit: int) -> bool:
    try:
        return path.is_file() and not is_link_or_junction(path) and path.stat().st_size <= limit
    except OSError:
        return False


def _read_parameters(csv_path: Path, result_root: Path) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    parent = csv_path.parent
    for folder in (parent, *parent.parents):
        if folder != result_root and result_root not in folder.parents:
            break
        args_path = folder / "args.yaml"
        if "args" not in parameters and _small_regular_file(args_path, 1024 * 1024):
            try:
                import yaml

                loaded = yaml.safe_load(args_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    parameters = _json_value(loaded)
            except Exception:  # noqa: BLE001 - malformed optional metadata must not hide CSV metrics
                pass
        metadata_path = folder / "training_metadata.json"
        if not metadata and _small_regular_file(metadata_path, 1024 * 1024):
            try:
                loaded_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(loaded_metadata, dict):
                    metadata = _json_value(loaded_metadata)
            except (OSError, ValueError):
                pass
        if parameters and metadata:
            break
    result: dict[str, Any] = {}
    if parameters:
        result["args"] = parameters
    if metadata:
        result["training_metadata"] = metadata
    return result


def _parse_metrics_csv(path: Path, relative: str, root: Path) -> dict[str, Any] | None:
    try:
        size = path.stat().st_size
        if size <= 0 or size > _MAX_CSV_BYTES:
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                return None
            rows: list[dict[str, int | float]] = []
            truncated = False
            for row in reader:
                if len(rows) >= _MAX_CSV_ROWS:
                    truncated = True
                    break
                numeric = {str(key).strip(): parsed for key, value in row.items()
                           if key is not None and (parsed := _number(value)) is not None}
                if numeric:
                    rows.append(numeric)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not rows:
        return None

    is_test = path.name.casefold().startswith("test_metrics")
    # Per-class test rows are not epochs. Show them in the dedicated test table
    # rather than promoting the final class to a whole-model comparison.
    if is_test and "Class" in reader.fieldnames and len(rows) > 1:
        return None
    split = "test" if is_test else "val"
    source_name = "test_metrics.csv" if is_test else "results.csv"
    metric_names = [name for name in rows[-1] if name != "epoch" and (
        name.startswith("metrics/") or name.casefold() in {"map50", "map50-95", "precision", "recall", "fitness"}
    )]
    metrics = {
        name: {"value": rows[-1][name], "split": split, "source": f"{source_name}:last"}
        for name in metric_names
    }
    best_key = "metrics/mAP50-95(B)" if any("metrics/mAP50-95(B)" in row for row in rows) else (
        "fitness" if any("fitness" in row for row in rows) else None
    )
    best_row = max((row for row in rows if best_key in row), key=lambda row: row[best_key]) if best_key else rows[-1]
    run_path = path.parent.parent if is_test and path.parent.name.casefold() == "tests" else path.parent
    run_id = run_path.relative_to(root).as_posix()
    return {
        "path": relative,
        "sha256": digest,
        "size": size,
        "run_id": run_id,
        "split": split,
        "source": f"{source_name}:last",
        "epoch_count": len(rows),
        "row_count": len(rows),
        "truncated": truncated,
        "last": rows[-1],
        "best": best_row,
        "best_by": best_key,
        "metrics": metrics,
        "parameters": _read_parameters(path, root),
    }


def collect_metric_summaries(result_path: str | Path | None, allowed_root: str | Path) -> list[dict[str, Any]]:
    if not result_path:
        return []
    base = Path(allowed_root).resolve()
    raw_root = Path(result_path)
    if has_link_component(base, raw_root):
        return []
    try:
        root = raw_root.resolve(strict=True)
    except OSError:
        return []
    if (root != base and base not in root.parents) or not root.is_dir():
        return []
    summaries = []
    for current, dirs, names in os.walk(root, followlinks=False):
        folder = Path(current)
        dirs[:] = [name for name in dirs if not is_link_or_junction(folder / name)]
        for name in names:
            if name.casefold() != "results.csv" and not (
                name.casefold().startswith("test_metrics") and name.casefold().endswith(".csv")
            ):
                continue
            path = folder / name
            if is_link_or_junction(path) or not path.is_file() or has_link_component(root, path):
                continue
            relative = path.relative_to(root).as_posix()
            summary = _parse_metrics_csv(path, relative, root)
            if summary:
                summaries.append(summary)
    summaries.sort(key=lambda item: item["path"])
    return summaries


def compare_metric_summaries(current: dict[str, Any], previous_jobs: list[dict[str, Any]]) -> dict[str, Any]:
    current_metrics = current.get("metric_summaries") or []
    data_fingerprint = current.get("data_fingerprint")
    base = {"status": "unavailable", "reason": "Нет метрик в завершённом задании.", "runs": []}
    if not current_metrics:
        return base
    if not data_fingerprint:
        base["reason"] = "Сравнение скрыто: для этого урока не объявлен проверяемый набор входных данных."
        return base

    candidates = [job for job in previous_jobs
                  if job.get("job_id") != current.get("job_id")
                  and job.get("state") == "passed"
                  and job.get("unit_id") == current.get("unit_id")
                  and job.get("track") == current.get("track")
                  and job.get("attempt_id") == current.get("attempt_id")]
    if not candidates:
        base["reason"] = "В этой попытке ещё нет предыдущего успешного запуска для сравнения."
        return base
    if not any(job.get("unit_version", 1) == current.get("unit_version", 1) for job in candidates):
        base["reason"] = "Сравнение скрыто: предыдущий результат относится к другой версии урока."
        return base
    compatible = [job for job in candidates
                  if job.get("unit_version", 1) == current.get("unit_version", 1)
                  and job.get("data_fingerprint") == data_fingerprint
                  and job.get("metric_summaries")]
    if not compatible:
        base["reason"] = "Сравнение скрыто: входные данные изменились с прошлого успешного задания."
        return base
    for previous in sorted(compatible, key=lambda job: job.get("created_at", 0), reverse=True):
        previous_runs = {item.get("run_id"): item for item in previous.get("metric_summaries", [])}
        comparisons = []
        for current_run in current_metrics:
            previous_run = previous_runs.get(current_run.get("run_id"))
            if not previous_run or current_run.get("split") != previous_run.get("split"):
                continue
            values = {}
            for name, metric in (current_run.get("metrics") or {}).items():
                earlier = (previous_run.get("metrics") or {}).get(name)
                if not earlier or metric.get("split") != earlier.get("split") or metric.get("source") != earlier.get("source"):
                    continue
                values[name] = {
                    "current": metric["value"], "previous": earlier["value"],
                    "delta": metric["value"] - earlier["value"],
                    "split": metric["split"], "source": metric["source"],
                }
            if values:
                comparisons.append({"run_id": current_run.get("run_id"), "metrics": values})
        if comparisons:
            return {"status": "comparable", "reason": "", "previous_job_id": previous.get("job_id"),
                    "previous_created_at": previous.get("created_at"), "runs": comparisons}
    base["reason"] = "Предыдущий запуск использует другие метрики или другой split; сравнение не показано."
    return base


def compare_selected_metric_summaries(current: dict[str, Any], selected: dict[str, Any]) -> dict[str, Any]:
    """Compare two explicitly selected attempts only when data and metric meaning match."""
    unavailable = {"status": "unavailable", "reason": "Результаты нельзя сопоставить.", "runs": []}
    if current.get("unit_id") != selected.get("unit_id") or current.get("track") != selected.get("track"):
        unavailable["reason"] = "Можно сравнивать только один и тот же урок и маршрут."
        return unavailable
    if current.get("attempt_id") == selected.get("attempt_id"):
        unavailable["reason"] = "Выберите задание из другой попытки этого урока."
        return unavailable
    current_version = current.get("unit_version", 1)
    selected_version = selected.get("unit_version", 1)
    if current_version != selected_version or current_version != current.get("current_unit_version", current_version):
        unavailable["reason"] = "Версии урока различаются; сравнение не показано."
        return unavailable
    current_result = current.get("result")
    selected_result = selected.get("result")
    if (isinstance(current_result, dict) and current_result.get("stale")
            or isinstance(selected_result, dict) and selected_result.get("stale")):
        unavailable["reason"] = "Один из результатов устарел относительно исходников."
        return unavailable
    if not current.get("data_fingerprint") or current.get("data_fingerprint") != selected.get("data_fingerprint"):
        unavailable["reason"] = "Входные данные попыток различаются; изменение метрик нельзя приписать обучению."
        return unavailable
    raw_current_runs = current.get("metric_summaries")
    raw_selected_runs = selected.get("metric_summaries")
    current_runs = [item for item in raw_current_runs if isinstance(item, dict)] if isinstance(raw_current_runs, list) else []
    selected_runs = [item for item in raw_selected_runs if isinstance(item, dict)] if isinstance(raw_selected_runs, list) else []
    if not current_runs or not selected_runs:
        unavailable["reason"] = "В одном из заданий нет сохранённых числовых метрик."
        return unavailable

    selected_by_id = {item.get("run_id"): item for item in selected_runs
                      if isinstance(item, dict) and item.get("run_id")}
    pairs = [(item, selected_by_id[item.get("run_id")]) for item in current_runs
             if isinstance(item, dict) and item.get("run_id") in selected_by_id]
    if not pairs and len(current_runs) == len(selected_runs) == 1:
        pairs = [(current_runs[0], selected_runs[0])]
    comparisons = []
    for current_run, selected_run in pairs:
        current_metrics = current_run.get("metrics") or {}
        selected_metrics = selected_run.get("metrics") or {}
        if not isinstance(current_metrics, dict) or not isinstance(selected_metrics, dict):
            continue
        values = {}
        for name in current_metrics.keys() & selected_metrics.keys():
            metric, previous = current_metrics[name], selected_metrics[name]
            if not isinstance(metric, dict) or not isinstance(previous, dict):
                continue
            split, previous_split = metric.get("split"), previous.get("split")
            source, previous_source = metric.get("source"), previous.get("source")
            if (not isinstance(split, str) or not split or split != previous_split
                    or not isinstance(source, str) or not source or source != previous_source):
                continue
            current_value, previous_value = metric.get("value"), previous.get("value")
            if (isinstance(current_value, bool) or not isinstance(current_value, (int, float))
                    or isinstance(previous_value, bool) or not isinstance(previous_value, (int, float))
                    or not math.isfinite(current_value) or not math.isfinite(previous_value)):
                continue
            values[name] = {
                "current": current_value,
                "previous": previous_value,
                "delta": current_value - previous_value,
                "split": split,
                "source": source,
            }
        if values:
            comparisons.append({
                "run_id": current_run.get("run_id"),
                "previous_run_id": selected_run.get("run_id"),
                "metrics": values,
            })
    if not comparisons:
        unavailable["reason"] = "Нет общих метрик с одинаковым split и источником; сравнение не показано."
        return unavailable
    return {
        "status": "comparable",
        "reason": "Версия урока, входные данные, split и источник метрик совпадают.",
        "previous_job_id": selected.get("job_id"),
        "previous_attempt_id": selected.get("attempt_id"),
        "previous_created_at": selected.get("created_at"),
        "runs": comparisons,
    }
