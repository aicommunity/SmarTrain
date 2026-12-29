"""Invoke student code only in a supervised child. No expected values here."""
from __future__ import annotations

import contextlib
import json
import runpy
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace


def invoke(ns, case):
    op, args = case["function"], case["args"]
    if not callable(ns.get(op)):
        raise ValueError(f"В solution.py нужна функция {op}")
    fn = ns[op]
    events = []

    def factory(path):
        events.append(["model", str(path)])
        return SimpleNamespace(train=train, val=val)

    def train(**params):
        events.append(["train", params])
        return None

    def val(**params):
        events.append(["val", params])
        return "metrics"

    def predict(**params):
        events.append(["predict", params])
        return ["frame"]

    if op == "train_model":
        def controlled_training(method, **kwargs):
            if method is not train:
                raise ValueError("Передайте метод train полученной модели")
            method(**kwargs)
            return 2.5

        value = fn(*args, factory, controlled_training)
    elif op == "evaluate":
        value = fn(*args, factory)
    elif op == "predict_frames":
        value = fn(SimpleNamespace(predict=predict), *args)
    elif op == "class_metrics":
        indices, values, names = args
        box = SimpleNamespace(ap_class_index=indices, class_result=values.__getitem__)
        value = fn(box, {int(k): v for k, v in names.items()})
    elif op == "read_dataset":
        path = Path("sample.json")
        path.write_text(json.dumps(args[0]), encoding="utf-8")
        value = fn(path, args[1])
    elif op == "run_series":
        def run_one(size):
            events.append(["run", size])
            return args[1][str(size)].copy()
        out = Path(f"out-{case['index']}")
        out.mkdir()
        fn(args[0], run_one, out)
        table = out / "series.json"
        if table.stat().st_size > 65536:
            raise ValueError("series.json слишком велик")
        value = json.loads(table.read_text(encoding="utf-8"))
    else:
        value = fn(*args)
    return {"value": value, "events": events}


def error_record(exc):
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).name == "solution.py"]
    line = getattr(exc, "lineno", None) if isinstance(exc, SyntaxError) else None
    return {"error": type(exc).__name__, "line": line or (frames[-1].lineno if frames else None)}


def main():
    cases = json.loads(Path("cases.json").read_text(encoding="utf-8"))
    results = []
    try:
        # Keep student prints out of the protocol and cap the response size.
        with contextlib.redirect_stdout(sys.stderr):
            try:
                ns = runpy.run_path("solution.py", run_name="learn_solution")
            except Exception as exc:
                Path("response.json").write_text(json.dumps(error_record(exc)), encoding="utf-8")
                return 1
            for index, case in enumerate(cases):
                try:
                    value = invoke(ns, dict(case, index=index))
                    # Check serialization separately so one non-JSON return doesn't hide other failures.
                    record = json.loads(json.dumps(value, allow_nan=False))
                except Exception as exc:
                    record = error_record(exc)
                results.append(dict(index=index, **record))
        payload = json.dumps(results, allow_nan=False, ensure_ascii=False)
        if len(payload) > 250000:
            raise ValueError("Слишком большой результат функции")
        Path("response.json").write_text(payload, encoding="utf-8")
    except BaseException:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
