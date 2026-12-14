"""CPU worker that checks a static ONNX export against the source checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _prediction(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(value, dict):
        for item in value.values():
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError("Модель не вернула тензор предсказаний")


def run(weights: Path, onnx_path: Path, images: Path, imgsz: int, report_path: Path,
        rtol: float, atol: float) -> dict[str, Any]:
    import hashlib

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from PIL import Image
    from ultralytics import YOLO

    torch.set_num_threads(1)  # Match the independent verifier deterministically on CPU.

    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    onnx.checker.check_model(model_proto)
    if any(node.op_type == "NonMaxSuppression" for node in model_proto.graph.node):
        raise ValueError("Экспорт должен содержать сырые выходы без встроенного NMS")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    expected_shape = [1, 3, imgsz, imgsz]
    actual_shape = list(model_input.shape)
    if actual_shape != expected_shape:
        raise ValueError(f"ONNX input shape={actual_shape}, ожидается {expected_shape}")
    image_paths = sorted(path for path in images.iterdir()
                         if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"})
    if not image_paths:
        raise ValueError(f"Нет тестовых кадров в {images}")

    yolo = YOLO(str(weights))
    network = yolo.model
    if not isinstance(network, torch.nn.Module):
        raise ValueError("Checkpoint не содержит исполняемую нейросеть")
    network = network.to("cpu").eval()
    input_name = model_input.name
    comparisons = []
    for image_path in image_paths:
        with Image.open(image_path) as source:
            rgb = source.convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR)
            array = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        with torch.inference_mode():
            torch_output = _prediction(network(tensor)).detach().cpu().numpy()
        onnx_output = session.run(None, {input_name: array.astype(np.float32, copy=False)})[0]
        if torch_output.shape != onnx_output.shape:
            raise ValueError(f"{image_path.name}: формы outputs отличаются: {torch_output.shape} / {onnx_output.shape}")
        if not np.isfinite(torch_output).all() or not np.isfinite(onnx_output).all():
            raise ValueError(f"{image_path.name}: output содержит NaN или infinity")
        difference = np.abs(torch_output - onnx_output)
        max_abs = float(difference.max(initial=0.0))
        mean_abs = float(difference.mean())
        if not np.allclose(torch_output, onnx_output, rtol=rtol, atol=atol):
            raise ValueError(f"{image_path.name}: outputs не совпали, max_abs={max_abs:.8g}")
        comparisons.append({
            "image": image_path.name,
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "output_shape": list(torch_output.shape),
            "max_abs_error": max_abs,
            "mean_abs_error": mean_abs,
        })

    report = {
        "schema_version": 1,
        "status": "passed",
        "preprocessing": "RGB, resize to fixed square, float32 / 255, BCHW",
        "input_shape": expected_shape,
        "frames_checked": len(comparisons),
        "rtol": rtol,
        "atol": atol,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "comparisons": comparisons,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--imgsz", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or not math.isfinite(args.rtol) or not math.isfinite(args.atol):
        parser.error("imgsz must be positive and tolerances must be finite")
    try:
        report = run(args.weights, args.onnx, args.images, args.imgsz, args.report, args.rtol, args.atol)
    except Exception as exc:  # noqa: BLE001 - worker failures become a concise learner diagnostic
        print(f"ONNX parity failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    print(f"ONNX_INPUT_SHAPE={report['input_shape']}")
    print(f"ONNX_FRAMES_CHECKED={report['frames_checked']}")
    print(f"ONNX_MAX_ABS_ERROR={max(item['max_abs_error'] for item in report['comparisons']):.8g}")
    print("EXPORT_PARITY_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
