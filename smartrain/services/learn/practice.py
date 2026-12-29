"""Server-owned examples and grading of independent Python work."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

from .diagnostics import failure, feedback, issue, locate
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


def _exception(record, name):
    reason = record.get("error")
    syntax = reason in ("SyntaxError", "IndentationError", "TabError")
    known = ("TypeError", "IndexError", "KeyError", "ValueError", "NameError", "AttributeError",
             "NotImplementedError", "ZeroDivisionError", "FileNotFoundError", "ModuleNotFoundError")
    description = "Ошибка синтаксиса" if syntax else reason if reason in known else "Ошибка выполнения"
    line = record.get("line")
    location = {"line": line} if type(line) is int and line > 0 else {}
    hint = ("Проверьте отступы, скобки и двоеточия." if syntax else
            f"Проверьте определение {name}, аргументы и тип возвращаемого значения." if name else
            "Проверьте импорты и код вне функций.")
    return issue("syntax" if syntax else "exception", name or "Загрузка кода",
                 f"solution.py{':' + str(line) if location else ''} — {description}"
                 + (f" в {name}." if name else "."), hint, file="solution.py", **location)


def _compare(name, expected, events, record):
    if "error" in record:
        return _exception(record, name)
    value = record["value"]
    if not matches(record["events"], events):
        return issue("calls", name, f"{name} — нарушен порядок вызовов или переданы другие параметры.",
                     "Сверьте имена аргументов с заданием и передайте настройки из входных данных.", file="solution.py")
    if name == "class_metrics":
        if not isinstance(value, list) or not all(isinstance(row, dict) and type(row.get("class_id")) is int
                                                  for row in value):
            return issue("format", name, "class_metrics — проверьте формат результата.",
                         "Верните список словарей с целочисленным class_id.", file="solution.py")
        value = sorted(value, key=lambda x: x["class_id"])
        expected = sorted(expected, key=lambda x: x["class_id"])
    if (value in expected if name == "select_run" else matches(value, expected)):
        return None
    if name == "summarize" and isinstance(value, dict) and not matches(value.get("empty"), expected["empty"]):
        return issue("empty", name, "Кадры без рамок посчитаны неверно в summarize.",
                     "Проследите, когда увеличивается счётчик empty и как обрабатывается пустой список.", file="solution.py")
    return issue("value", name, f"{name} — результат не соответствует заданию.",
                 "Проверьте структуру ответа, типы данных и обработку граничных случаев.", file="solution.py")


def _valid_record(record, index):
    if not isinstance(record, dict) or type(record.get("index")) is not int or record["index"] != index:
        return False
    if "error" in record:
        return set(record) == {"index", "error", "line"} and isinstance(record["error"], str)
    return set(record) == {"index", "value", "events"} and isinstance(record["events"], list)


def probe_result(unit, project, *, extra=(), cancel_event=None, timeout=12):
    source = project / "solution.py"
    unchecked = tuple(FUNCTIONS[unit])
    if not source.is_file() or is_link_or_junction(source):
        return failure([issue("missing", "Загрузка кода", "Для этой попытки нужен solution.py.",
                              "Откройте обновлённое задание.")], unchecked=unchecked)
    tests = [*cases(unit), *extra]
    raw = source.read_bytes()
    with tempfile.TemporaryDirectory(prefix="learn-code-") as tmp:
        folder = Path(tmp)
        (folder / "solution.py").write_bytes(raw)
        payload = [{"function": name, "args": args} for name, args, _, _ in tests]
        (folder / "cases.json").write_text(json.dumps(payload), encoding="utf-8")
        result = run_command([sys.executable, "-I", "-u", "-X", "utf8", str(Path(__file__).with_name("practice_worker.py"))],
                             cwd=folder, timeout_sec=timeout, cancel_event=cancel_event)
        if result.get("cancelled") or (cancel_event and cancel_event.is_set()):
            return failure([issue("cancelled", "Функции", "Проверка отменена.", "Повторите её, когда будете готовы.")],
                           unchecked=unchecked, cancelled=True)
        if result.get("timeout"):
            return failure([issue("timeout", "Функции", "Истекло время проверки функции.",
                                  "Проверьте условие выхода из цикла в solution.py.")], unchecked=unchecked, timeout=True)
        response = folder / "response.json"
        try:
            if not response.is_file() or is_link_or_junction(response) or response.stat().st_size > 1024 * 1024:
                raise ValueError
            values = json.loads(response.read_text(encoding="utf-8"))
            if not result.get("ok") and isinstance(values, dict) and "error" in values:
                failures = [_exception(values, None)]
                locate(failures, "solution.py", raw)
                return failure(failures, unchecked=unchecked)
            if (not result.get("ok") or not isinstance(values, list) or not tests or len(values) != len(tests)
                    or not all(_valid_record(record, index) for index, record in enumerate(values))):
                raise ValueError
            failures = []
            for (name, _, expected, events), record in zip(tests, values):
                item = _compare(name, expected, events, record)
                if item:
                    failures.append(item)
        except (OSError, TypeError, KeyError, ValueError, OverflowError, RecursionError):
            return failure([issue("protocol", "Функции", "Нет полного допустимого результата solution.py.",
                                  "Проверьте, что каждая функция возвращает результат и не завершает программу.")],
                           unchecked=unchecked)
    if failures:
        locate(failures, "solution.py", raw)
        return failure(failures)
    detail = f"Функции проверены на {len(tests)} примерах."
    return dict(ok=True, detail=detail, message=detail, status=0, exit_code=0, **feedback([]))


def probe(unit, project, **options):
    """Keep the original two-value API used by existing course tools."""
    result = probe_result(unit, project, **options)
    return result["ok"], result["detail"]
