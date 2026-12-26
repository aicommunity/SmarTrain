"""Compare two confidence thresholds on the same held-out frames and checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

from smartrain.core.training.course_reference_model import reference_model_path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights
from smartrain.services.learn.lesson_inputs import selected_checkpoint
from smartrain.services.learn.training_cache import train_or_reuse

parser = argparse.ArgumentParser()
# learn-edit:conf ИЗМЕНИТЬ: порог для второго прогона; baseline всегда остаётся равным 0.25.
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()
execution = configure_learn_execution(training=True)
# Для всех трёх прогонов фиксируем один набор кадров и выбранное устройство.
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = selected_checkpoint(root, root / "runs" / "detect" / "learn_train" / "weights" / "best.pt")
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
from ultralytics import YOLO

# Проверочная копия не содержит прежних запусков; если нужно, обучаем модель для задания.
if weights == root / "runs" / "detect" / "learn_train" / "weights" / "best.pt":
    model = YOLO(starting_weights(execution))
    train_or_reuse(model.train,
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=execution.get("batch", 1), seed=execution.get("seed", 0), device=device,
        project=str(root / "runs" / "detect"), name="learn_train", exist_ok=True, verbose=False,
    )
if not weights.is_file():
    raise RuntimeError("Обучение не создало runs/detect/learn_train/weights/best.pt")

# Одинаковая CPU-арифметика в запуске и независимой проверке рамок.
import torch
import torchvision

torch.set_num_threads(1)
# Явно загружаем один NMS backend даже при использовании выбранных готовых весов.
if not callable(torchvision.ops.nms):
    raise RuntimeError("torchvision NMS недоступен")
model = YOLO(str(weights))
source = ds / "test" / "images"
# Сравниваем те же test-кадры, а не случайные изображения из проекта.
frames = sorted(path for path in source.iterdir() if path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".webp"})
if not frames:
    raise RuntimeError("В test/images нет изображений для predict")
checkpoint_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
frame_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frames}


from solution import predict_frames, summarize


def predict_at(selected_model, confidence: float, name: str) -> dict:
    # Сохраняем картинку и считаем предсказания по кадрам и классам до агрегации.
    results = predict_frames(selected_model, str(source), dict(
        conf=confidence, imgsz=64, device=device,
        batch=1, iou=0.7, max_det=300, agnostic_nms=False, half=False,
        project=str(root / "runs" / "detect"), name=name, exist_ok=True,
        # На маленьких кадрах подписи закрыли бы объекты. Числа по классам есть под кадром.
        save=True, line_width=1, show_labels=False, verbose=False,
    ))
    per_frame = []
    inputs: dict[str, list[int]] = {}
    for result in results:
        frame_name = Path(result.path).name
        class_counts: dict[str, int] = {}
        classes = result.boxes.cls.tolist() if result.boxes is not None else []
        inputs[frame_name] = [int(value) for value in classes]
        for class_id in inputs[frame_name]:
            key = str(class_id)
            class_counts[key] = class_counts.get(key, 0) + 1
        per_frame.append({
            "name": frame_name,
            "sha256": frame_hashes.get(frame_name),
            "box_count": len(classes),
            "class_counts": class_counts,
            "boxes": [{"class_id": int(row[5]), "confidence": float(row[4]), "xyxy": row[:4]}
                      for row in result.boxes.data.cpu().tolist()] if result.boxes is not None else [],
        })
    return {"summary": summarize(inputs), "conf": confidence, "imgsz": 64, "frames": per_frame, "output_dir": f"runs/detect/{name}"}


# Базовый порог неизменен; второй прогон использует значение, выбранное учеником.
baseline = predict_at(model, 0.25, "learn_predict_conf025")
selected = predict_at(model, args.conf, "learn_predict_selected")
# Эталон показывается отдельно и не подменяет checkpoint ученика.
reference_path = reference_model_path()
reference_model = YOLO(str(reference_path))
reference = predict_at(reference_model, args.conf, "learn_predict_reference")
report = {
    "schema_version": 1,
    "unit_id": "ult_04_predict",
    "device": device,
    "checkpoint": weights.relative_to(root).as_posix(),
    "checkpoint_sha256": checkpoint_hash,
    "reference": {
        **reference,
        "model": "SmarTrain Learn reference",
        "checkpoint": "course:assets/learn_reference/checkpoint/smartrain-learn-reference.pt",
        "checkpoint_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    },
    "baseline": baseline,
    "selected": selected,
}
report_path = root / "runs" / "detect" / "learn_predict_comparison" / "prediction_report.json"
# JSON связывает сравнение с хешами исходных кадров и обеих моделей.
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"PREDICT_BASELINE_CONF={baseline['conf']}")
print(f"PREDICT_SELECTED_CONF={selected['conf']}")
print(f"PREDICT_FRAME_COUNT={len(frames)}")
print(f"PREDICT_REPORT={report_path.relative_to(root).as_posix()}")
print("PREDICT_OK")
