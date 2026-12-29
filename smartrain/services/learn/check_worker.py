"""Run learner-defined function checks outside the HTTP service process."""

from __future__ import annotations

import contextlib
import json
import os
import runpy
import sys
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

    # Student output can contain private case inputs. Only the indexed return
    # values are needed by the parent, which has the expected answers.
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            namespace = runpy.run_path(str(script), run_name="learn_student_module")
            function = namespace.get(function_name)
            if not callable(function):
                raise ValueError
            results: list[dict[str, Any]] = []
            for index, call in enumerate(calls):
                try:
                    value = function(*(call.get("args") or []), **(call.get("kwargs") or {}))
                    results.append({"index": index, "value": json.loads(json.dumps(value, allow_nan=False))})
                except Exception:
                    results.append({"index": index, "error": True})
        print(json.dumps({"results": results}, ensure_ascii=False))
        return 0
    except BaseException:
        print(json.dumps({"error": True}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
