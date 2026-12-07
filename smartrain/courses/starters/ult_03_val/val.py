import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO

if not weights.is_file():
    model = YOLO("yolo11n.pt")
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
results = model.val(data=str(ds / "data.yaml"), imgsz=64, device=device, verbose=False)
map50 = 0.0
try:
    map50 = float(results.box.map50)
except Exception:
    try:
        map50 = float(getattr(results, "map50", 0.0) or 0.0)
    except Exception:
        map50 = 0.0
print("VAL_OK")
print(f"VAL_MAP={map50}")
