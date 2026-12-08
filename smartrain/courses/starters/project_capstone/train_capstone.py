"""Запустите короткое обучение для собственного итогового мини-проекта."""

import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from ultralytics import YOLO
from smartrain.core.training.managed_model_resolver import resolve_managed_model

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
# Здесь задаются параметры финального эксперимента и папка с его результатом.
model.train(
    data=str(ds / "data.yaml"),
    epochs=1,
    imgsz=64,  # ИЗМЕНИТЬ: выберите размер изображения для своего эксперимента
    batch=1,
    device=device,
    project=str(root / "runs" / "detect"),
    name="capstone",
    exist_ok=True,
    verbose=False,
)
print("CAPSTONE_OK")
