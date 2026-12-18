"""Measure Learn CPU recipes on validation images only. Run as python -m scripts.learn.calibrate_cpu."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from smartrain.core.training.managed_model_resolver import PINNED_MODELS, resolve_managed_model
from smartrain.services.learn.demo_dataset import DEFAULT_SEED, write_yolo_split_dataset

RECIPES = {"A": (24, 3), "B": (36, 3), "C": (48, 2), "D": (24, 3), "E": (36, 2),
           "F": (16, 2), "G": (12, 2), "init5": (120, 5), "init10": (120, 10)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(root, name, size, base):
    import torch
    import ultralytics
    import yaml

    count, epochs = RECIPES[name]
    init = name.startswith("init")
    size = 128 if init else size
    tag = f"{name}-{size}"
    folder = root / tag
    folder.mkdir(exist_ok=False, parents=True)
    data = write_yolo_split_dataset(folder, name="dataset", split_counts={
        "train": count + (48 if init else 0), "val": 12, "test": 12})
    manifest = json.loads((data / "dataset_manifest.json").read_text())
    train = manifest["files"][48:168] if init else manifest["files"][:count]
    # Explicit file list excludes every student scene from preparation of the starting model.
    if init:
        (data / "train.txt").write_text("".join("./" + item["image"] + "\n" for item in train))
        cfg = yaml.safe_load((data / "data.yaml").read_text())
        cfg["train"] = "train.txt"
        (data / "data.yaml").write_text(yaml.safe_dump(cfg))
    model = ultralytics.YOLO(str(base))
    start = time.monotonic()
    model.train(data=str(data / "data.yaml"), epochs=epochs, batch=4, imgsz=size,
                seed=DEFAULT_SEED, device="cpu", project=str(folder), name="fit", verbose=False, workers=0)
    seconds = time.monotonic() - start
    best = folder / "fit/weights/best.pt"
    opts = dict(data=str(data / "data.yaml"), split="val", device="cpu", project=str(folder),
                imgsz=size, batch=4, workers=0, verbose=False)
    metrics = ultralytics.YOLO(str(best)).val(**opts, name="score").box
    visible = ultralytics.YOLO(str(best)).val(**opts, name="visible", conf=0.25).box
    report = dict(recipe=name, epochs=epochs, train_images=count, batch=4, imgsz=size, seed=DEFAULT_SEED,
                  generator=manifest["generator_version"], ultralytics=ultralytics.__version__, torch=torch.__version__,
                  source=base.name, source_sha256=digest(base), sha256=digest(best), training_seconds=seconds,
                  map50=float(metrics.map50), recall=float(visible.mr), train=train)
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    print("MEASURE", {k: v for k, v in report.items() if k != "train"}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("recipes", nargs="+", choices=RECIPES)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    base = args.initial or Path(resolve_managed_model("yolo11n.pt"))
    if not args.initial and digest(base) != PINNED_MODELS["yolo11n.pt"]["sha256"]:
        raise ValueError("Unexpected base checkpoint")
    for recipe in args.recipes:
        measure(args.root.resolve(), recipe, args.size, base)
