import argparse
import math
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.core.training.managed_model_resolver import resolve_managed_model

parser = argparse.ArgumentParser()
# ИЗМЕНИТЬ: размер изображения для оценки можно сравнить с размером обучения.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO
# Если checkpoint ещё не создан, сначала выполняется короткое обучение.
if not weights.is_file():
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=64,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name="learn_train",
        exist_ok=True,
        verbose=False,
    )
model = YOLO(str(weights))
# val измеряет качество на validation split и возвращает числовые метрики.
results = model.val(data=str(ds / "data.yaml"), imgsz=args.imgsz, device=device, verbose=False)
try:
    map50 = float(results.box.map50)
except (AttributeError, TypeError, ValueError) as exc:
    raise RuntimeError("Ultralytics не вернул числовую метрику box.map50") from exc
if not math.isfinite(map50):
    raise RuntimeError(f"Ultralytics вернул некорректную метрику box.map50={map50!r}")
print("VAL_OK")
print(f"VAL_IMGSZ={args.imgsz}")
print(f"VAL_MAP={map50:.6f}")
