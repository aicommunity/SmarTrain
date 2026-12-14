"""Re-evaluate packaged reference on its original val/test without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrain.core.training.course_reference_model import reference_model_manifest, reference_model_path
from smartrain.services.learn.demo_dataset import write_yolo_split_dataset
from smartrain.services.learn.exercise_support import detection_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = reference_model_manifest()
    dataset = write_yolo_split_dataset(args.out, name="reference-data", profile="reference",
        seed=manifest["dataset"]["seed"], split_counts=manifest["dataset"]["split_counts"])
    generated = json.loads((dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    packaged = json.loads((reference_model_path().parent.parent / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    if generated["files"] != packaged["files"]:
        raise ValueError("Generated reference images/labels differ from the accepted packaged dataset")
    from ultralytics import YOLO

    model = YOLO(str(reference_model_path()))
    report = {"dataset_files_match": True, "generator_version": generated["generator_version"],
              "checkpoint": manifest["checkpoint"], "splits": {}}
    for split in ("val", "test"):
        metrics = model.val(data=str(dataset / "data.yaml"), split=split, imgsz=128, batch=16,
            device="cpu", project=str(args.out), name=split, exist_ok=True, verbose=False)
        summary, classes = detection_summary(metrics, model.names)
        report["splits"][split] = {"metrics": summary, "classes": classes}
    test = report["splits"]["test"]
    report["passed"] = test["metrics"]["map50"] >= .60 and all(row["map50"] >= .40 for row in test["classes"])
    (args.out / "reference-validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
