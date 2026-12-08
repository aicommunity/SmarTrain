import argparse
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.core.training.managed_model_resolver import resolve_managed_model

parser = argparse.ArgumentParser()
# ИЗМЕНИТЬ: conf — порог уверенности; меньший порог оставляет больше рамок.
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()
print(f"PREDICT_CONF={args.conf}")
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
model = YOLO(str(weights))
source = ds / "train" / "images"
# predict применяет готовый checkpoint к новым изображениям и сохраняет рамки.
model.predict(
    source=str(source),
    conf=args.conf,
    imgsz=64,
    device=device,
    project=str(root / "runs" / "detect"),
    name="learn_predict",
    exist_ok=True,
    save=True,
    verbose=False,
)
print("PREDICT_OK")
