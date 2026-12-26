"""Time two independent CPU runs on the real Learn data. No test images are read."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "smartrain/courses/assets/learn_real"
WEIGHTS_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def volume(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def run(weights, directory, size):
    import psutil
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils

    # select_device resets the torch thread count on every CPU selection.
    torch_utils.NUM_THREADS = 1
    torch.set_num_threads(1)
    if sha(weights) != WEIGHTS_SHA:
        raise ValueError("Supply the original Ultralytics assets v8.3.0 yolo11n.pt")
    directory.mkdir(parents=True)
    start = time.perf_counter()
    data = directory / "data"
    for split in ("train", "val"):
        shutil.copytree(PACK / split, data / split)
    manifest = json.loads((PACK / "manifest.json").read_text())
    for frame in manifest["frames"]:
        if not frame["image"].startswith("test/"):
            for kind in ("image", "label"):
                if sha(data / frame[kind]) != frame[kind + "_sha256"]:
                    raise ValueError(frame[kind])
    yaml = data / "data.yaml"
    yaml.write_text("train: train/images\nval: val/images\nnames: " + json.dumps(manifest["names"]) + "\n")
    settings = dict(epochs=12, batch=4, seed=20261209, imgsz=size, workers=0, device="cpu",
                    cache=False, plots=False, amp=False, verbose=False, deterministic=True)
    result = dict(settings=settings, python=platform.python_version(), torch=torch.__version__,
                  ultralytics=ultralytics.__version__, weights_sha256=WEIGHTS_SHA,
                  manifest_sha256=sha(PACK / "manifest.json"), data_bytes=volume(data),
                  prep_s=time.perf_counter() - start)
    start = time.perf_counter()
    YOLO(str(weights)).train(data=str(yaml), project=str(directory), name="train", **settings)
    result.update(train_s=time.perf_counter() - start, train_bytes=volume(directory / "train"),
                  torch_threads=torch.get_num_threads())
    best = directory / "train/weights/best.pt"
    result.update(best_sha256=sha(best))
    with (directory / "train/results.csv").open(newline="", encoding="utf-8") as handle:
        last = list(csv.DictReader(handle))[-1]
    result.update(last_map50=float(last["metrics/mAP50(B)"]))
    start = time.perf_counter()
    model = YOLO(str(best))
    metrics = model.val(data=str(yaml), split="val", device="cpu", imgsz=size, batch=4,
                        workers=0, plots=False, verbose=False, project=str(directory), name="check")
    result.update(check_s=time.perf_counter() - start, metrics=metrics.results_dict)
    result["map50_by_class"] = {model.names[int(cid)]: float(metrics.box.class_result(pos)[2])
                                for pos, cid in enumerate(metrics.box.ap_class_index)}
    for conf in (0.25, 0.6):
        predictions = model.predict(source=str(data / "val/images"), conf=conf, iou=0.7,
                                    imgsz=size, device="cpu", batch=1, verbose=False)
        result[f"predictions_{conf}"] = {Path(p.path).name: len(p.boxes) for p in predictions}
    memory = psutil.Process().memory_info()
    result.update(output_bytes=volume(directory), peak_wset=getattr(memory, "peak_wset", None))
    (directory / "pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("size", type=int, choices=(192, 320))
    args = parser.parse_args()
    os.environ.update(YOLO_OFFLINE="true", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      YOLO_CONFIG_DIR=str(args.output.resolve() / "config"))
    run(args.weights.resolve(), args.output.resolve() / str(args.size), args.size)
