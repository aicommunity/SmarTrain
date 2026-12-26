"""Fixed optional CPU experiment; never grades or changes learner achievements."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def run(root: Path, baseline: Path) -> dict:
    from ultralytics import YOLO

    from smartrain.core.training.managed_model_resolver import resolve_managed_model
    from smartrain.services.learn.demo_dataset import seed_demo_into_project
    from smartrain.services.learn.execution_profile import configure_cpu_threads

    configure_cpu_threads(default=1)

    dataset = seed_demo_into_project(root, profile="cpu_experiment")
    started = time.monotonic()
    model_path = resolve_managed_model("yolo11n.pt")
    if model_path is None:
        raise FileNotFoundError("Подготовьте yolo11n.pt перед экспериментом")
    model = YOLO(model_path)
    model.train(data=str(dataset / "data.yaml"), epochs=10, imgsz=128, batch=4, device="cpu",
                seed=20261209, project=str(root / "runs/detect"), name="learn_train", exist_ok=True,
                verbose=False)
    elapsed = time.monotonic() - started
    checkpoint = root / "runs/detect/learn_train/weights/best.pt"
    comparison = {}
    for label, weights in (("baseline", baseline), ("experiment", checkpoint)):
        candidate = YOLO(str(weights))
        metrics = candidate.val(data=str(dataset / "data.yaml"), split="test", imgsz=128, batch=4,
                                device="cpu", project=str(root / "runs/detect"), name=f"experiment_{label}",
                                exist_ok=True, verbose=False)
        comparison[label] = {"weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                             "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                             "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}
        candidate.predict(source=str(dataset / "test/images"), imgsz=128, conf=0.25, device="cpu",
                          save=True, project=str(root / "runs/detect"), name=f"experiment_{label}_images",
                          exist_ok=True, verbose=False)
    report = {"schema_version": 1, "profile": "cpu_experiment", "train_images": 120,
              "test_images": 64, "epochs": 10, "imgsz": 128, "batch": 4, "seed": 20261209,
              "training_seconds": elapsed, "comparison": comparison,
              "interpretation": "Различаются стартовые веса, данные, бюджет и размер входа; рост качества не гарантируется."}
    path = root / "runs/detect/experiment-comparison.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    run(Path.cwd(), args.baseline)


if __name__ == "__main__":
    main()
