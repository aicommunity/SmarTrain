"""Verify an installed Learn package with a real training job and inference on CUDA 0."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
from pathlib import Path

import yaml


def verify(root: Path, model: Path | None) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError("Expected a new, empty test workspace")
    os.environ.update(SMART_TRAIN_LEARN_ROOT=str(root.resolve()), SMART_TRAIN_LEARN_DEVICE="0",
                      SMART_TRAIN_LEARN_PROFILE="cuda", YOLO_AUTOINSTALL="False",
                      SMART_TRAIN_FORCE_NON_INTERACTIVE="1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 0 is required for this acceptance run")
    from smartrain.core.training.managed_model_resolver import PINNED_MODELS
    from smartrain.services.learn.workspace import LearningWorkspace

    ws = LearningWorkspace(root)
    if model is not None:
        if hashlib.sha256(model.read_bytes()).hexdigest() != PINNED_MODELS["yolo11n.pt"]["sha256"]:
            raise ValueError("Wrong yolo11n.pt checksum")
        cache = ws.state_dir / "assets" / "models"
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model, cache / "yolo11n.pt")
    if not ws.model_status(ws.units["ult_02_train"])[0]["ready"]:
        ws.prepare_model("yolo11n.pt")
    uid = "ult_02_train"
    ws.create_project(uid, "operator")
    code = ws.read_code(uid, "operator", "solution.py")
    solution = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/learn_pilot_solutions.py"))
    ws.save_code(uid, solution["SOLUTIONS"][uid], code["sha256"], "operator", "solution.py")
    result = ws.run_check(unit_id=uid, track="operator", device="0")
    if not result["ok"] or str(result["device"]) not in ("0", "cuda:0") or result.get("skipped"):
        raise RuntimeError(f"CUDA training failed: {result.get('detail')} {str(result.get('stderr'))[-2000:]}")
    folder = Path(result["workdir"])
    run = folder / "runs/detect/learn_train"
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    if str(args["device"]) not in ("0", "cuda:0") or args["epochs"] != 20:
        raise RuntimeError("The training job did not use the CUDA course profile")
    weights = run / "weights/best.pt"
    from ultralytics import YOLO

    detector = YOLO(str(weights))
    frame = next((folder / "dataset/test/images").glob("*.*"))
    predictions = detector.predict(source=str(frame), device="0", imgsz=64, verbose=False)
    if len(predictions) != 1 or str(detector.predictor.device) != "cuda:0":
        raise RuntimeError("No CUDA inference result")
    return {"job_id": result["job_id"], "device": str(detector.predictor.device), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "epochs": args["epochs"], "model": str(weights),
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "frame": frame.name, "detections": len(predictions[0].boxes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.root, args.model), indent=2, ensure_ascii=False)
    (args.root / "cuda.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
