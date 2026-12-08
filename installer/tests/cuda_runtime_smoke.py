"""Run a tiny train/validation/predict cycle on the installed CUDA runtime."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any


def _write_dataset(root: Path) -> tuple[Path, Path]:
    import cv2
    import numpy as np
    import yaml

    dataset = root / "dataset"
    for split, count in (("train", 4), ("val", 2)):
        images = dataset / "images" / split
        labels = dataset / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = np.full((96, 96, 3), 24 + index * 12, dtype=np.uint8)
            cv2.rectangle(image, (24, 24), (72, 72), (20 + index * 20, 220, 40), -1)
            name = f"{split}-{index}.jpg"
            if not cv2.imwrite(str(images / name), image):
                raise OSError(f"could not create synthetic image: {images / name}")
            (labels / f"{Path(name).stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    data_yaml = root / "dataset.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(dataset.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "object"},
    }, sort_keys=False), encoding="utf-8")
    return data_yaml, dataset / "images" / "val" / "val-0.jpg"


def _jsonable_metrics(value: Any) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, raw in getattr(value, "results_dict", {}).items():
        try:
            result[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return result


def run(runtime_manifest: Path, work_root: Path) -> dict[str, Any]:
    work_root.mkdir(parents=True, exist_ok=True)
    os.environ["SMARTRAIN_RUNTIME_MANIFEST"] = str(runtime_manifest.resolve())
    os.environ["YOLO_CONFIG_DIR"] = str((work_root / "ultralytics-config").resolve())
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["WANDB_DISABLED"] = "true"

    from smartrain.core.training.managed_model_resolver import (
        configure_managed_runtime,
        managed_compute_profile,
        resolve_managed_model,
    )

    configure_managed_runtime()

    import torch
    from ultralytics import YOLO

    if managed_compute_profile() != "cuda":
        raise RuntimeError("installed runtime manifest is not the CUDA profile")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("installed PyTorch runtime cannot initialize CUDA")
    device = torch.device("cuda:0")
    values = torch.ones((2, 2), device=device)
    if values.sum().item() != 4:
        raise RuntimeError("CUDA tensor operation returned an unexpected value")
    torch.cuda.synchronize(device)

    model_path = resolve_managed_model("yolo11n.pt")
    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError("the bundled YOLO checkpoint could not be resolved")

    data_yaml, prediction_source = _write_dataset(work_root)
    training = YOLO(model_path)
    training.train(
        data=str(data_yaml), imgsz=64, epochs=1, batch=2, workers=0, device=0,
        project=str(work_root / "runs" / "train"), name="cuda-smoke", exist_ok=True,
        plots=False, verbose=False, save=True, val=True, amp=False, cache=False,
    )
    train_dir = Path(training.trainer.save_dir)
    best = train_dir / "weights" / "best.pt"
    checkpoint = best if best.is_file() else train_dir / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError("one-epoch CUDA training did not write a checkpoint")

    validator = YOLO(str(checkpoint))
    metrics = validator.val(data=str(data_yaml), imgsz=64, batch=2, workers=0,
                            device=0, plots=False, verbose=False)
    predictor = YOLO(str(checkpoint))
    predictions = predictor.predict(
        source=str(prediction_source), imgsz=64, device=0, save=True, verbose=False,
        project=str(work_root / "runs" / "predict"), name="cuda-smoke", exist_ok=True,
    )
    prediction_dir = Path(predictor.predictor.save_dir)
    images = sorted(path for path in prediction_dir.iterdir()
                    if path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(predictions) != 1 or not images:
        raise RuntimeError("CUDA predict did not write an image result")
    torch.cuda.synchronize(device)

    props = torch.cuda.get_device_properties(device)
    return {
        "ok": True,
        "profile": "cuda",
        "device": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "checkpoint": str(checkpoint),
        "training_dir": str(train_dir),
        "validation_metrics": _jsonable_metrics(metrics),
        "prediction_images": [str(path) for path in images],
        "checks": ["cuda_tensor", "one_epoch_train", "val", "predict_image"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.runtime_manifest, args.work_root)
        code = 0
    except Exception as exc:  # noqa: BLE001 - smoke reports the complete runtime failure
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc(limit=20)}
        code = 1
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.report)
    print(json.dumps(report, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
