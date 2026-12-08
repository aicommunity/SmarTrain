"""Сравните два коротких обучения с разными значениями imgsz."""

import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from ultralytics import YOLO
from smartrain.core.training.managed_model_resolver import resolve_managed_model

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
# ИЗМЕНИТЬ: подберите два размера, чтобы сравнить время и метрики запусков.
for name, imgsz in (("knob_a", 64), ("knob_b", 96)):
    print(f"KNOB_RUN={name} IMGSZ={imgsz}")
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=imgsz,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name=name,
        exist_ok=True,
        verbose=False,
    )
print("KNOBS_OK")
