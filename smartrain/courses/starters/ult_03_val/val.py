"""Validate the lesson checkpoint and write a structured, inspectable report."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from smartrain.core.training.course_reference_model import reference_model_path
from smartrain.core.training.managed_model_resolver import resolve_managed_model
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution
from smartrain.services.learn.lesson_inputs import selected_checkpoint


def finite_number(value, name: str) -> float:
    # Нечисловые значения не превращаем в ноль: это скрыло бы ошибку метрики.
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"Ultralytics вернул некорректное значение {name}={value!r}")
    return number


parser = argparse.ArgumentParser()
# ИЗМЕНИТЬ: размер изображения для оценки можно сравнить с размером обучения.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution()
# Данные и checkpoint находятся в текущем проекте; устройство берётся из профиля Learn.
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = selected_checkpoint(root, root / "runs" / "detect" / "learn_train" / "weights" / "best.pt")
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
from ultralytics import YOLO

# Проверочная копия не содержит старых результатов; при необходимости создаём свежий checkpoint.
if not weights.is_file():
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=1, device=device,
        project=str(root / "runs" / "detect"), name="learn_train", exist_ok=True, verbose=False,
    )
if not weights.is_file():
    raise RuntimeError("Обучение не создало runs/detect/learn_train/weights/best.pt")

# Сначала измеряем решение ученика на выбранном размере входа.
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
# Ultralytics хранит метрики класса отдельно; связываем их индексы с именами модели.
names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
class_metrics = []
class_indexes = [int(value) for value in getattr(box, "ap_class_index", [])]
for class_id, class_name in sorted((int(key), str(value)) for key, value in names.items()):
    if class_id not in class_indexes:
        continue
    precision, recall, ap50, ap50_95 = box.class_result(class_indexes.index(class_id))
    class_metrics.append({
        "class_id": class_id,
        "name": class_name,
        "precision": finite_number(precision, f"{class_name}.precision"),
        "recall": finite_number(recall, f"{class_name}.recall"),
        "map50": finite_number(ap50, f"{class_name}.mAP50"),
        "map50_95": finite_number(ap50_95, f"{class_name}.mAP50-95"),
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
    "checkpoint": weights.relative_to(root).as_posix(),
    "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    "result_dir": run_dir.relative_to(root).as_posix(),
    "metrics": metric_values,
    "per_class": class_metrics,
}
# Повторяем оценку на том же split и размере для комплектного эталонного checkpoint.
reference_path = reference_model_path()
reference_model = YOLO(str(reference_path))
reference_results = reference_model.val(
    data=str(ds / "data.yaml"), imgsz=args.imgsz, device=device,
    project=str(root / "runs" / "detect"), name="learn_reference_val", exist_ok=True, verbose=False,
)
reference_box = getattr(reference_results, "box", None)
if reference_box is None:
    raise RuntimeError("Ultralytics не вернул метрики эталонной модели")
reference_metrics = {
    "precision": finite_number(reference_box.mp, "reference.precision"),
    "recall": finite_number(reference_box.mr, "reference.recall"),
    "map50": finite_number(reference_box.map50, "reference.mAP50"),
    "map50_95": finite_number(reference_box.map, "reference.mAP50-95"),
}
reference_names = reference_model.names if isinstance(reference_model.names, dict) else dict(enumerate(reference_model.names))
reference_class_indexes = [int(value) for value in getattr(reference_box, "ap_class_index", [])]
reference_classes = []
for class_id, class_name in sorted((int(key), str(value)) for key, value in reference_names.items()):
    if class_id not in reference_class_indexes:
        continue
    precision, recall, ap50, ap50_95 = reference_box.class_result(reference_class_indexes.index(class_id))
    reference_classes.append({
        "class_id": class_id,
        "name": class_name,
        "precision": finite_number(precision, f"reference.{class_name}.precision"),
        "recall": finite_number(recall, f"reference.{class_name}.recall"),
        "map50": finite_number(ap50, f"reference.{class_name}.mAP50"),
        "map50_95": finite_number(ap50_95, f"reference.{class_name}.mAP50-95"),
    })
try:
    reference_run_dir = Path(reference_results.save_dir).resolve()
except (AttributeError, TypeError):
    reference_run_dir = root / "runs" / "detect" / "learn_reference_val"
report["reference"] = {
    "source": "packaged course reference checkpoint",
    "checkpoint_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    "imgsz": args.imgsz,
    "metrics": reference_metrics,
    "per_class": reference_classes,
    "result_dir": reference_run_dir.relative_to(root).as_posix(),
}
report_path = run_dir / "validation_report.json"
# Сохраняем источник, параметры и метрики обеих моделей для панели результатов.
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for metric, value in metric_values.items():
    print(f"VAL_{metric.upper()}={value:.6f}")
print(f"VAL_IMGSZ={args.imgsz}")
print(f"REFERENCE_VAL_MAP50={reference_metrics['map50']:.6f}")
print(f"VAL_REPORT={report_path.relative_to(root).as_posix()}")
print("VAL_OK")
