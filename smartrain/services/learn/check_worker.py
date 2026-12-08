"""Run learner-defined function checks outside the HTTP service process."""

from __future__ import annotations

import contextlib
import io
import json
import runpy
import sys
import traceback
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3:
        return 2
    script = Path(argv[0]).resolve()
    function_name = argv[1]
    calls = json.loads(argv[2])
    if not isinstance(calls, list):
        print(json.dumps({"error": "calls must be a list"}))
        return 2

    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            namespace = runpy.run_path(str(script), run_name="learn_student_module")
            function = namespace.get(function_name)
            if not callable(function):
                raise ValueError(f"function {function_name!r} is missing")
            results: list[dict[str, Any]] = []
            for call in calls:
                try:
                    value = function(*(call.get("args") or []), **(call.get("kwargs") or {}))
                    try:
                        value = json.loads(json.dumps(value, ensure_ascii=False))
                    except (TypeError, ValueError):
                        value = repr(value)
                    results.append({"value": value, "output": captured.getvalue()})
                except BaseException as exc:  # noqa: BLE001 - return learner errors as diagnostics
                    results.append({"error": f"{type(exc).__name__}: {exc}", "output": captured.getvalue()})
        print(json.dumps({"results": results, "output": captured.getvalue()}, ensure_ascii=False))
        return 0
    except BaseException as exc:  # noqa: BLE001 - keep all learner exceptions inside the worker
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                          "output": captured.getvalue()}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
