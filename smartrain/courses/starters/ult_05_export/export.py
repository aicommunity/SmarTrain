import argparse
import os
from pathlib import Path
from smartrain.core.training.managed_model_resolver import resolve_managed_model

try:
    import onnx  # noqa: F401
except ModuleNotFoundError as exc:
    raise RuntimeError("Для экспорта установите зависимость: pip install -e '.[learn-export]'") from exc

from smartrain.services.learn.demo_dataset import seed_demo_into_project

parser = argparse.ArgumentParser()
# ИЗМЕНИТЬ: задайте размер входного изображения для экспортируемой модели.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO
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
# Экспорт преобразует checkpoint в переносимый формат ONNX.
model = YOLO(str(weights))
print(f"EXPORT_IMGSZ={args.imgsz}")
model.export(format="onnx", imgsz=args.imgsz)
print("EXPORT_OK")
