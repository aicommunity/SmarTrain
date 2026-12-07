import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from ultralytics import YOLO

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
model = YOLO("yolo11n.pt")
model.train(
    data=str(ds / "data.yaml"),
    epochs=1,
    imgsz=64,
    batch=1,
    device=device,
    project=str(root / "runs" / "detect"),
    name="capstone",
    exist_ok=True,
    verbose=False,
)
readme = root / "README.md"
if not readme.is_file() or len(readme.read_text(encoding="utf-8").strip()) < 80:
    readme.write_text(
        "Capstone: synthetic YOLO dataset -> Ultralytics yolo11n 1-epoch train -> weights in runs/.\n"
        "This README documents the mini pipeline for the SmarTrain learn course.\n",
        encoding="utf-8",
    )
print("CAPSTONE_OK")
