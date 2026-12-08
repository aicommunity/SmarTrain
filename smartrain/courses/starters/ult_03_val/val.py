"""Validate the lesson checkpoint and write a structured, inspectable report."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from smartrain.core.training.managed_model_resolver import resolve_managed_model
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution


def finite_number(value, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"Ultralytics вернул некорректное значение {name}={value!r}")
    return number


parser = argparse.ArgumentParser()
# ИЗМЕНИТЬ: размер изображения для оценки можно сравнить с размером обучения.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution()
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
from ultralytics import YOLO

# A check copy starts without previous run outputs; prepare its own checkpoint when needed.
if not weights.is_file():
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=1, device=device,
        project=str(root / "runs" / "detect"), name="learn_train", exist_ok=True, verbose=False,
    )
if not weights.is_file():
    raise RuntimeError("Обучение не создало runs/detect/learn_train/weights/best.pt")

model = YOLO(str(weights))
results = model.val(
    data=str(ds / "data.yaml"), imgsz=args.imgsz, device=device,
    project=str(root / "runs" / "detect"), name="learn_val", exist_ok=True, verbose=False,
)
box = getattr(results, "box", None)
if box is None:
    raise RuntimeError("Ultralytics не вернул метрики обнаружения")
metric_values = {
    "precision": finite_number(box.mp, "precision"),
    "recall": finite_number(box.mr, "recall"),
    "map50": finite_number(box.map50, "mAP50"),
    "map50_95": finite_number(box.map, "mAP50-95"),
}
names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
class_metrics = []
class_indexes = [int(value) for value in getattr(box, "ap_class_index", [])]
for class_id, class_name in sorted((int(key), str(value)) for key, value in names.items()):
    if class_id not in class_indexes:
        continue
    precision, recall, _f1, average_precision = box.class_result(class_indexes.index(class_id))
    ap_values = list(average_precision)
    class_metrics.append({
        "class_id": class_id,
        "name": class_name,
        "precision": finite_number(precision, f"{class_name}.precision"),
        "recall": finite_number(recall, f"{class_name}.recall"),
        "map50": finite_number(ap_values[0], f"{class_name}.mAP50"),
        "map50_95": finite_number(sum(ap_values) / len(ap_values), f"{class_name}.mAP50-95"),
    })

try:
    run_dir = Path(results.save_dir).resolve()
except (AttributeError, TypeError):
    run_dir = root / "runs" / "detect" / "learn_val"
run_dir.mkdir(parents=True, exist_ok=True)
report = {
    "schema_version": 1,
    "unit_id": "ult_03_val",
    "imgsz": args.imgsz,
    "device": device,
    "checkpoint": "runs/detect/learn_train/weights/best.pt",
    "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    "metrics": metric_values,
    "per_class": class_metrics,
}
report_path = run_dir / "validation_report.json"
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for metric, value in metric_values.items():
    print(f"VAL_{metric.upper()}={value:.6f}")
print(f"VAL_IMGSZ={args.imgsz}")
print(f"VAL_REPORT={report_path.relative_to(root).as_posix()}")
print("VAL_OK")
