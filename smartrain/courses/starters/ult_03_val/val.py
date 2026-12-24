"""Validate the lesson checkpoint and write a structured, inspectable report."""

import argparse
import hashlib
import json
from pathlib import Path

from smartrain.core.training.course_reference_model import reference_model_path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights
from smartrain.services.learn.exercise_support import detection_summary
from smartrain.services.learn.lesson_inputs import selected_checkpoint
from smartrain.services.learn.training_cache import train_or_reuse

parser = argparse.ArgumentParser()
# learn-edit:imgsz ИЗМЕНИТЬ: размер изображения для оценки можно сравнить с размером обучения.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution(training=True)
# Данные и checkpoint находятся в текущем проекте; устройство берётся из профиля Learn.
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = selected_checkpoint(root, root / "runs" / "detect" / "learn_train" / "weights" / "best.pt")
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
from ultralytics import YOLO

# Проверочная копия не содержит старых результатов; при необходимости создаём свежий checkpoint.
if weights == root / "runs" / "detect" / "learn_train" / "weights" / "best.pt":
    model = YOLO(starting_weights(execution))
    train_or_reuse(model.train,
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=execution.get("batch", 1), seed=execution.get("seed", 0), device=device,
        project=str(root / "runs" / "detect"), name="learn_train", exist_ok=True, verbose=False,
    )
if not weights.is_file():
    raise RuntimeError("Обучение не создало runs/detect/learn_train/weights/best.pt")

# Сначала измеряем решение ученика на выбранном размере входа.
from solution import class_metrics as extract_classes
from solution import evaluate

config = dict(data=str(ds / "data.yaml"), imgsz=args.imgsz, device=device,
              project=str(root / "runs" / "detect"), name="learn_val", exist_ok=True, verbose=False)
results = evaluate(str(weights), config, YOLO)
metric_values, _ = detection_summary(results, results.names)
class_metrics = extract_classes(results.box, results.names)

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
# Тот же формат таблицы позволяет сопоставить классы двух моделей.
reference_metrics, reference_classes = detection_summary(reference_results, reference_model.names)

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
