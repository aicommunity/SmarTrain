"""Server-owned examples and grading of independent Python work."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

from .runner import run_command
from .safe_paths import is_link_or_junction

FUNCTIONS = {
    "ult_02_train": ["train_model"],
    "ult_03_val": ["evaluate", "class_metrics"],
    "ult_04_predict": ["predict_frames", "summarize"],
    "st_02_scan": ["read_dataset"],
    "st_05_analyze": ["select_run"],
    "lab_01_prep": ["frame_share"],
    "lab_02_knobs": ["run_series"],
}
METRIC = "train_best_metrics/mAP50-95(B)"
FIELDS = ("precision", "recall", "map50", "map50_95")


def summarize(frames):
    counts = {}
    for ids in frames.values():
        for ident in ids:
            key = str(ident)
            counts[key] = counts.get(key, 0) + 1
    return dict(empty=sum(not ids for ids in frames.values()), total=sum(counts.values()), classes=counts)


def best(rows, metric, dataset_hash):
    valid = []
    for row in rows:
        if row.get("dataset_hash") != dataset_hash or row.get("training_ok") != "True":
            continue
        try:
            number = float(row[metric])
        except (ValueError, KeyError, TypeError):
            continue
        if 0 <= number <= 1:
            valid.append((number, row["run_name"]))
    return [name for value, name in valid if value == max(valid)[0]] or [None]


def share(labels, ident):
    n = len(labels)
    hits = sum(ident in ids for ids in labels.values())
    return dict(count=hits, total=n, share=hits / n if n else None)


def cases(unit):
    if unit == "ult_04_predict":
        for conf in (0.25, 0.01):
            params = dict(conf=conf, imgsz=64, iou=0.7)
            yield "predict_frames", ["test frames", params], ["frame"], [["predict", dict(params, source="test frames")]]
        for objects in ([[], [0, 1, 1], []], [[1], [], [0, 1], [1]], [[], []], [[0]], []):
            frames = {f"{i}.jpg": ids for i, ids in enumerate(objects)}
            yield "summarize", [frames], summarize(frames), []
    elif unit == "ult_02_train":
        for size, epochs in ((64, 3), (96, 7), (128, 1)):
            options = dict(imgsz=size, epochs=epochs, data="my set/data.yaml", project=f"runs/{size}", device="cpu")
            path = f"start {size}.pt"
            yield "train_model", [dict(weights=path, options=options)], 2.5, [["model", path], ["train", options]]
    elif unit == "ult_03_val":
        for size in (64, 96):
            params = dict(data="set/data.yaml", imgsz=size, device="cpu")
            yield "evaluate", ["my best.pt", params], "metrics", [["model", "my best.pt"], ["val", params]]
        for ids in ([1, 0], [0, 1], [1], []):
            names = {0: "helmet", 1: "vest"}
            rows = [[0.0, 0.3, 0.6, 0.4], [1.0, 0.7, 0.8, 0.2]][:len(ids)]
            expected = [dict(class_id=k, name=names[k], **dict(zip(FIELDS, row))) for k, row in zip(ids, rows)]
            yield "class_metrics", [ids, rows, names], expected, []
    elif unit == "st_02_scan":
        def entry(name, count):
            return dict(elements_count=count, classes={"helmet": 0, "vest": 1},
                        data_path=f"datasets/{name}", source_ref=f"raw_data/{name}", modified=False)
        for key in ("second", "first", "missing"):
            data = {"first": entry("first", 17), "second": entry("second", 41)}
            expected = None if key not in data else dataset_row(data, key)
            yield "read_dataset", [data, key], expected, []
    elif unit == "st_05_analyze":
        for metric, scores in ((METRIC, ["0.25", "0.61"]), ("quality", ["0.94", "0.61"]),
                               (METRIC, ["0", "", "NaN"]), (METRIC, ["0.4", "0.4"]), (METRIC, [])):
            rows = [dict(run_name=str(i), training_ok="True", dataset_hash="x", **{metric: v})
                    for i, v in enumerate(scores)]
            rows.extend([dict(run_name="bad", training_ok="False", dataset_hash="x", **{metric: "1"}),
                         dict(run_name="other", training_ok="True", dataset_hash="z", **{metric: "1"})])
            yield "select_run", [rows, metric, "x"], best(rows, metric, "x"), []
    elif unit == "lab_01_prep":
        for labels, ident in (({"a": [1, 1], "b": [], "c": [0]}, 1), ({"a": [1], "b": [0]}, 0),
                              ({"a": []}, 1), ({}, 0)):
            yield "frame_share", [labels, ident], share(labels, ident), []
    elif unit == "lab_02_knobs":
        for sizes in ([64, 96], [128, 64, 96], [96]):
            records = {str(s): dict(imgsz=s, time_s=s / 8, map50=1 - s / 128) for s in sizes}
            yield "run_series", [sizes, records], [records[str(i)] for i in sizes], [["run", s] for s in sizes]
    else:
        raise ValueError("У этого задания нет отдельной функции")


def dataset_row(data, key):
    return {"name": key, **{k: data[key][k] for k in ("elements_count", "classes", "data_path", "source_ref")}}


def matches(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(map(matches, actual, expected))
    if type(expected) is float:
        return type(actual) in (float, int) and math.isclose(actual, expected, abs_tol=1e-7)
    return type(actual) is type(expected) and actual == expected


def probe(unit, project, *, extra=(), cancel_event=None, timeout=12):
    source = project / "solution.py"
    if not source.is_file() or is_link_or_junction(source):
        return False, "Для этой попытки нужен solution.py. Откройте обновлённое задание."
    tests = [*cases(unit), *extra]
    with tempfile.TemporaryDirectory(prefix="learn-code-") as tmp:
        folder = Path(tmp)
        (folder / "solution.py").write_bytes(source.read_bytes())
        payload = [{"function": name, "args": args} for name, args, _, _ in tests]
        (folder / "cases.json").write_text(json.dumps(payload), encoding="utf-8")
        result = run_command([sys.executable, "-I", "-u", "-X", "utf8", str(Path(__file__).with_name("practice_worker.py"))],
                             cwd=folder, timeout_sec=timeout, cancel_event=cancel_event)
        if not result.get("ok"):
            reason = "Проверка отменена" if result.get("cancelled") else "Истекло время проверки функции"
            return False, reason if result.get("cancelled") or result.get("timeout") else str(
                result.get("stderr") or result.get("error") or "Ошибка функции")[-600:]
        response = folder / "response.json"
        if not response.is_file() or is_link_or_junction(response) or response.stat().st_size > 1024 * 1024:
            return False, "Нет допустимого результата solution.py."
        try:
            values = json.loads(response.read_text(encoding="utf-8"))
            if not isinstance(values, list) or len(values) != len(tests):
                raise ValueError
            for (name, args, expected, events), record in zip(tests, values):
                value = record["value"]
                if not matches(record["events"], events):
                    return False, f"{name}: проверьте вызовы и параметры. Ожидалось {events}, получено {record['events']!s:.250}"
                if name == "class_metrics":
                    value = sorted(value, key=lambda x: x["class_id"])
                    expected = sorted(expected, key=lambda x: x["class_id"])
                if name == "select_run":
                    if value in expected:
                        continue
                elif matches(value, expected):
                    continue
                if name == "summarize" and isinstance(value, dict) and value.get("empty") != expected["empty"]:
                    return False, (f"Кадры без рамок для {args[0]!s:.180}: ожидалось {expected['empty']}, "
                                   f"получено {value.get('empty')}. Проверьте, что считает цикл.")
                return False, f"{name}({args!s:.160}): ожидалось {expected!s:.220}, получено {value!s:.220}. Проверьте вход и формат ответа."
        except (TypeError, KeyError, ValueError, OverflowError):
            return False, "Проверьте тип и структуру результата solution.py."
    return True, f"Функции проверены на {len(tests)} примерах."
