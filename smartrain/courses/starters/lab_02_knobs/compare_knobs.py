"""Сравните два коротких обучения с разными значениями imgsz."""

import csv
import os
import time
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
    started = time.perf_counter()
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
    elapsed = time.perf_counter() - started
    # Последняя строка results.csv — метрики на val после последней эпохи.
    rows = list(csv.DictReader((root / "runs" / "detect" / name / "results.csv").open(encoding="utf-8")))
    last = {key.strip(): value for key, value in rows[-1].items()} if rows else {}
    map50 = float(last.get("metrics/mAP50(B)") or 0.0)
    print(f"KNOB_RESULT={name} imgsz={imgsz} time_s={elapsed:.1f} map50={map50:.4f}")
print("KNOBS_OK")
