"""Сравните два коротких обучения с разными значениями imgsz."""

import csv
import json
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from smartrain.core.training.managed_model_resolver import resolve_managed_model
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution

root = Path(__file__).resolve().parent
# Профиль выбирает CPU/CUDA, объём данных и число эпох для обоих запусков.
execution = configure_learn_execution()
# Один и тот же проект данных используется в обоих опытах для честного сравнения.
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
SIZE_A = 64
# learn-edit:second_size ИЗМЕНИТЬ: для переноса задайте SIZE_B = 128; первый вариант оставьте 64.
SIZE_B = 96
run_summaries = []
# Цикл повторяет обучение с одинаковыми параметрами, кроме размера изображения.
for name, imgsz in (("knob_a", SIZE_A), ("knob_b", SIZE_B)):
    print(f"KNOB_RUN={name} IMGSZ={imgsz}")
    started = time.perf_counter()
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=execution["epochs"],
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
    with (root / "runs" / "detect" / name / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"{name}: results.csv has no metric rows")
    last = {key.strip(): value for key, value in rows[-1].items()} if rows else {}
    raw_map50 = last.get("metrics/mAP50(B)")
    if raw_map50 in (None, ""):
        raise RuntimeError(f"{name}: results.csv has no metrics/mAP50(B)")
    map50 = float(raw_map50)
    if not (0 <= map50 <= 1):
        raise RuntimeError(f"{name}: mAP50 must be between 0 and 1, got {map50}")
    # Берём фактически сохранённые параметры Ultralytics, а не только значения Python.
    args_path = root / "runs" / "detect" / name / "args.yaml"
    args_data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
    run_summaries.append({
        "name": name,
        "imgsz": imgsz,
        "epochs": args_data.get("epochs"),
        "batch": args_data.get("batch"),
        "device": args_data.get("device"),
        "model": args_data.get("model"),
        "data": args_data.get("data"),
        "time_s": round(elapsed, 3),
        "metrics": {"mAP50(B)": map50},
        "metrics_source": f"runs/detect/{name}/results.csv:last",
        "args_path": f"runs/detect/{name}/args.yaml",
        "checkpoint_path": f"runs/detect/{name}/weights/best.pt",
    })
    print(f"KNOB_RESULT={name} imgsz={imgsz} time_s={elapsed:.1f} map50={map50:.4f}")

report_path = root / "runs" / "detect" / "knob_comparison.json"
# Сводка позволяет интерфейсу показать оба запуска рядом с их метриками и временем.
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps({"schema_version": 1, "runs": run_summaries}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
print("KNOBS_OK")
