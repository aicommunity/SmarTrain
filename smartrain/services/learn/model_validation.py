"""Service-owned model verification; all model loading happens in a child process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import uuid
from pathlib import Path

from smartrain.services.learn.runner import run_command


def verify(kind: str, project: Path, parameters: dict, context: dict) -> tuple[bool, str]:
    destination = project.parent / ".validation" / f"{uuid.uuid4().hex}.json"
    destination.parent.mkdir(exist_ok=True)
    callback = context.get("output_callback")
    if callback:
        callback("stdout", f"Независимая проверка {kind}…\n")
    result = run_command(
        [sys.executable, "-m", __name__, "--kind", kind, "--parameters", json.dumps(parameters),
         "--output", str(destination)],
        cwd=project, timeout_sec=float(context.get("validation_timeout", 120)),
        cancel_event=context.get("cancel_event"), output_callback=callback,
    )
    if not result["ok"]:
        context["validation_status"] = 4 if result.get("cancelled") else 3 if result.get("timeout") else 1
        return False, (result.get("error") or result.get("stderr") or result.get("stdout") or
                       "Независимая проверка модели не завершена")[-2000:]
    try:
        report = json.loads(destination.read_text(encoding="utf-8"))
        if report.get("validator_version") != 1 or report.get("status") != "passed":
            return False, "Worker не подтвердил результат модели"
    except (OSError, ValueError):
        return False, "Worker не сохранил корректный отчёт проверки"
    context.setdefault("independent_validations", []).append({"kind": kind, "report": str(destination), **report})
    return True, f"Независимая проверка {kind} пройдена"


def _checkpoint(parameters: dict) -> dict:
    import torch
    from ultralytics import YOLO

    path = Path(parameters["weights"])
    model = YOLO(str(path))
    if model.task != parameters.get("task", "detect") or not model.names:
        raise ValueError("Checkpoint не содержит ожидаемую задачу и классы")
    if parameters.get("classes") and list(model.names.values()) != parameters["classes"]:
        raise ValueError("Классы checkpoint не соответствуют учебному набору")
    network = model.model
    if not isinstance(network, torch.nn.Module):
        raise ValueError("Checkpoint не содержит исполняемую нейросеть")
    network = network.to("cpu").float().eval()
    with torch.inference_mode():
        outputs = network(torch.zeros(1, 3, 64, 64))

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    values = list(tensors(outputs))
    if not values or any(not torch.isfinite(value).all().item() for value in values):
        raise ValueError("Forward модели вернул пустой или нечисловой результат")
    return {"task": model.task, "class_count": len(model.names),
            "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _predict(parameters: dict) -> dict:
    import torch
    import torchvision
    from ultralytics import YOLO

    torch.set_num_threads(1)
    if not callable(torchvision.ops.nms):
        raise RuntimeError("torchvision NMS недоступен")
    payload = json.loads(Path(parameters["report"]).read_text(encoding="utf-8"))
    images = Path(parameters["images"])
    weights = Path(parameters["weights"])
    from smartrain.core.training.course_reference_model import reference_model_path

    for label in ("baseline", "selected", "reference"):
        group = payload[label]
        model = YOLO(str(reference_model_path() if label == "reference" else weights))
        actual = {}
        expected_frames = {row["name"]: row for row in group["frames"]}
        for result in model.predict(source=str(images), conf=float(group["conf"]),
                                    imgsz=64, device=parameters["device"], batch=1, iou=0.7, max_det=300,
                                    agnostic_nms=False, half=False, save=False, verbose=False):
            if isinstance(result, torch.Tensor):
                raise ValueError(f"{label}: ожидались результаты детекции с путями к изображениям")
            counts: dict[str, int] = {}
            for value in result.boxes.cls.tolist() if result.boxes is not None else []:
                key = str(int(value))
                counts[key] = counts.get(key, 0) + 1
            name = Path(result.path).name
            actual[name] = counts
            observed = torch.as_tensor(result.boxes.data).cpu().tolist() if result.boxes is not None else []
            claimed = expected_frames.get(name, {}).get("boxes")
            if not isinstance(claimed, list) or len(claimed) != len(observed):
                raise ValueError(f"{label}/{name}: отсутствуют сохранённые предсказания рамок")
            for box, row in zip(claimed, observed):
                values = [*box["xyxy"], box["confidence"], box["class_id"]]
                if len(values) != 6 or not all(math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-3)
                                               for a, b in zip(values, row)):
                    raise ValueError(f"{label}/{name}: координаты, класс или confidence рамки не совпали")
        expected = {row["name"]: row["class_counts"] for row in group["frames"]}
        if actual != expected:
            raise ValueError(f"{label}: число рамок по классам не совпало с независимым inference")
    return {"groups_checked": 3, "frames_checked": len(actual),
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}


def check_metrics(payload, metrics, rows):
    for key, actual in metrics.items():
        value = payload["metrics"][key]
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isclose(value, actual, abs_tol=0.0005):
            raise ValueError(f"{key}: ожидалось {actual:.5f}, получено {value}")
    supplied = {row["class_id"]: row for row in payload["per_class"]}
    if len(supplied) != len(rows) or len(payload["per_class"]) != len(rows):
        raise ValueError("Различаются классы в отчёте и в отдельной оценке")
    for row in rows:
        claimed = supplied[row["class_id"]]
        for key, actual in row.items():
            value = claimed[key]
            if isinstance(actual, float):
                if type(value) in (float, int) and 0 <= value <= 1 and math.isclose(actual, value, abs_tol=0.0005):
                    continue
            elif type(actual) is type(value) and actual == value:
                continue
            raise ValueError(f"{row['name']}.{key}: ожидалось {actual}, получено {value}")


def _validation(parameters):
    import tempfile

    import torch
    from ultralytics import YOLO

    from smartrain.services.learn.exercise_support import detection_summary

    torch.set_num_threads(2)
    report = json.loads(Path(parameters["report"]).read_text(encoding="utf-8"))
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, payload in (("weights", report), ("reference", report["reference"])):
            model = YOLO(parameters[name])
            values = model.val(data=parameters["data"], imgsz=parameters["imgsz"], device=parameters["device"],
                               split="val", project=tmp, name=name, plots=False, verbose=False)
            summary, rows = detection_summary(values, model.names)
            check_metrics(payload, summary, rows)
            results[name] = summary
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("checkpoint", "onnx", "onnx_structure", "predict", "validation", "project"), required=True)
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        parameters = json.loads(args.parameters)
        if parameters.get("device", "cpu") == "cpu" and args.kind in {"validation", "predict", "project"}:
            from smartrain.services.learn.execution_profile import configure_cpu_threads

            configure_cpu_threads(default=1)
        if args.kind == "checkpoint":
            result = _checkpoint(parameters)
        elif args.kind == "validation":
            result = _validation(parameters)
        elif args.kind == "project":
            from smartrain.services.learn.capstone import validate_analysis
            result = validate_analysis(parameters)
        elif args.kind == "onnx_structure":
            import onnx

            path = Path(parameters["onnx"])
            model = onnx.load(str(path), load_external_data=False)
            onnx.checker.check_model(model)
            result = {"onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        elif args.kind == "predict":
            result = _predict(parameters)
        else:
            from smartrain.services.learn.export_parity_worker import run

            result = run(Path(parameters["weights"]), Path(parameters["onnx"]),
                         Path(parameters["images"]), int(parameters["imgsz"]), args.output,
                         float(parameters["rtol"]), float(parameters["atol"]))
            claimed = json.loads(Path(parameters["claimed_report"]).read_text(encoding="utf-8"))
            claims = {item["image"]: item for item in claimed["comparisons"]}
            for actual in result["comparisons"]:
                reported = float(claims[actual["image"]]["max_abs_error"])
                if not math.isclose(reported, actual["max_abs_error"], rel_tol=1e-3, abs_tol=1e-6):
                    raise ValueError(f"Численная ошибка кадра {actual['image']} в отчёте не совпала с независимой сверкой")
        args.output.write_text(json.dumps({**result, "status": "passed", "validator_version": 1}), encoding="utf-8")
        return 0
    except Exception as exc:
        print(f"Проверка {args.kind}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
