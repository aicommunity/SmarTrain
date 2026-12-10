"""Fixed, isolated Learn demonstrations (never executes learner-supplied code)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from smartrain.core.training.managed_model_resolver import PINNED_MODELS, managed_runtime_model, verified_cached_model
from smartrain.services.learn import LEARN_ROOT_ENV

RESULT_MARKER = "SMARTRAIN_DEMO_RESULT\t"
SUPPORTED_DEMOS = {"yolo_info"}


def worker_argv(demo_id: str) -> list[str]:
    if demo_id not in SUPPORTED_DEMOS:
        raise ValueError(f"Неизвестная демонстрация: {demo_id}")
    return [sys.executable, "-m", "smartrain.services.learn.demo_worker", "--demo-id", demo_id]


def pinned_model_path(name: str, learn_root: str | os.PathLike[str] | None = None) -> Path | None:
    return managed_runtime_model(name) or verified_cached_model(name, learn_root)


def yolo_info_report(learn_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    spec = PINNED_MODELS["yolo11n.pt"]
    path = pinned_model_path("yolo11n.pt", learn_root)
    if path is None:
        raise FileNotFoundError(
            "Модель yolo11n.pt не подготовлена. Выполните `smartrain learn doctor --prefetch` "
            "при доступной сети и повторите демонстрацию."
        )

    from ultralytics import YOLO

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        model = YOLO(str(path))
        model.info()

    core = getattr(model, "model", None)
    if core is None:
        raise RuntimeError("Checkpoint не содержит модель")
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        public_names = {str(key): str(value) for key, value in names.items()}
    elif isinstance(names, (list, tuple)):
        public_names = {str(index): str(value) for index, value in enumerate(names)}
    else:
        raise RuntimeError("Ultralytics не вернул список классов модели")
    try:
        parameter_count = sum((int(parameter.numel()) for parameter in core.parameters()), 0)
        layer_count = len(core.model)
    except (AttributeError, TypeError) as exc:
        raise RuntimeError("Не удалось прочитать структуру готовой модели") from exc
    task = str(getattr(model, "task", None) or getattr(core, "task", None) or "unknown")
    ordered_names = [public_names[key] for key in sorted(public_names, key=lambda value: int(value))]
    return {
        "schema_version": 1,
        "demo_id": "yolo_info",
        "model": "yolo11n.pt",
        "task": task,
        "class_count": len(public_names),
        "names": public_names,
        "class_names_sample": ordered_names[:10],
        "helmet_in_classes": any(name.casefold() == "helmet" for name in public_names.values()),
        "source_checkpoint": "yolo11n.pt",
        "layers": layer_count,
        "parameters": parameter_count,
        "source": {
            "version": spec["version"],
            "license": spec["license"],
            "sha256": spec["sha256"],
        },
        "info_output": captured.getvalue().strip()[:4000],
    }


def parse_report(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        if not line.startswith(RESULT_MARKER):
            continue
        try:
            value = json.loads(line[len(RESULT_MARKER):])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def run_demo_process(demo_id: str, learn_root: str | os.PathLike[str], *, timeout: float = 300) -> dict[str, Any]:
    """Synchronous CLI adapter for the same fixed worker used by async browser jobs."""
    command = worker_argv(demo_id)
    env = os.environ.copy()
    env[LEARN_ROOT_ENV] = str(Path(learn_root).resolve())
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        completed = subprocess.run(command, cwd=str(Path(learn_root).resolve()), env=env,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Демонстрация не завершилась за {timeout:g} секунд") from exc
    report = parse_report(completed.stdout)
    if completed.returncode != 0 or report is None:
        detail = (completed.stderr or completed.stdout).strip()[-4000:]
        raise RuntimeError(detail or "Демонстрация не создала структурированный отчёт")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-id", required=True, choices=sorted(SUPPORTED_DEMOS))
    args = parser.parse_args(argv)
    try:
        if args.demo_id != "yolo_info":
            raise ValueError(f"Неизвестная демонстрация: {args.demo_id}")
        report = yolo_info_report(os.environ.get(LEARN_ROOT_ENV))
    except Exception as exc:  # noqa: BLE001 - worker failures become learner-visible diagnostics
        print(f"DEMO_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    print(RESULT_MARKER + json.dumps(report, ensure_ascii=False, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
