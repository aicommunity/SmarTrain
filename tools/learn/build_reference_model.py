"""Build and independently evaluate the Learn course's reference checkpoint.

This is an authoring tool. The course UI and package installation never run it.
Run from the repository root with the pinned SmarTrain/Ultralytics environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from smartrain.core.training.managed_model_resolver import PINNED_MODELS, prefetch_learn_model
from smartrain.services.learn.demo_dataset import DEFAULT_SEED, GENERATOR_VERSION, write_yolo_split_dataset

REFERENCE_CONFIG = {
    "model": "yolo11n.pt",
    "imgsz": 128,
    "epochs": 50,
    "batch": 16,
    "seed": DEFAULT_SEED,
    "dataset_profile": "reference",
    # Acceptance is tied to the synthetic scene (generator v3, built at mAP50 0.933, mAP50-95 0.729).
    # The reference must be good but not perfect: lessons ult_03/ult_04 discuss its errors, so a model
    # near 1.0 (the v2 scene gave 0.995) is as wrong as a broken one. A rebuild outside the band points
    # to broken data or training. Retune only together with the scene.
    "minimum_test_map50": 0.80,
    "maximum_test_map50": 0.95,
    "minimum_test_map50_95": 0.60,
    "minimum_class_ap50": 0.80,
    # At the default conf=0.25 the test split must show both kinds of error for the lessons to discuss.
    "minimum_errors_at_default_conf": 1,
}


class _Tee:
    def __init__(self, console: TextIO, log: TextIO) -> None:
        self.console = console
        self.log = log

    def write(self, value: str) -> int:
        self.console.write(value)
        self.log.write(value)
        return len(value)

    def flush(self) -> None:
        self.console.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return self.console.isatty()

    def fileno(self) -> int:
        return self.console.fileno()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_test_metrics(results: Any, model_names: dict[int, str] | None = None) -> dict[str, Any]:
    """Convert Ultralytics validation metrics to finite, named JSON values."""
    metrics_object = getattr(results, "metrics", None) or results
    box = getattr(metrics_object, "box", None)
    if box is None:
        raise ValueError("Ultralytics did not return detection metrics")
    names_value = (model_names or getattr(results, "names", None)
                   or getattr(metrics_object, "names", None))
    if not isinstance(names_value, dict):
        raise ValueError("Unable to map test metrics to dataset class names")
    names = {int(key): str(value) for key, value in names_value.items()}
    ap_values = list(getattr(box, "ap50", []))
    class_indexes = list(getattr(box, "ap_class_index", []))
    per_class: dict[str, dict[str, float]] = {}
    for metric_index, class_index in enumerate(class_indexes):
        if metric_index >= len(ap_values):
            continue
        class_name = names.get(int(class_index), str(class_index))
        value = float(ap_values[metric_index])
        per_class[class_name] = {"ap50": value}
    mean_ap50 = float(box.map50)
    mean_ap50_95 = float(getattr(box, "map", float("nan")))
    values = [mean_ap50, mean_ap50_95, *(row["ap50"] for row in per_class.values())]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Test returned a missing or non-finite AP50 or mAP50-95 value")
    return {"map50": mean_ap50, "map50_95": mean_ap50_95, "classes": per_class}


ACCEPTANCE_KEYS = ("map50_passed", "map50_95_passed", "class_ap50_passed", "errors_passed")


def acceptance_result(metrics: dict[str, Any], errors: dict[str, Any] | None = None) -> dict[str, Any]:
    class_values = {name: float(row["ap50"]) for name, row in metrics["classes"].items()}
    expected_classes = {"helmet", "vest"}
    default = ((errors or {}).get("thresholds") or {}).get("0.25") or {}
    minimum_errors = int(REFERENCE_CONFIG["minimum_errors_at_default_conf"])
    return {
        "map50_minimum": REFERENCE_CONFIG["minimum_test_map50"],
        "map50_maximum": REFERENCE_CONFIG["maximum_test_map50"],
        "map50_95_minimum": REFERENCE_CONFIG["minimum_test_map50_95"],
        "class_ap50_minimum": REFERENCE_CONFIG["minimum_class_ap50"],
        "errors_minimum": minimum_errors,
        "map50_passed": (REFERENCE_CONFIG["minimum_test_map50"] <= float(metrics["map50"])
                         <= REFERENCE_CONFIG["maximum_test_map50"]),
        "errors_passed": (int(default.get("fp", 0)) >= minimum_errors
                          and int(default.get("fn", 0)) >= minimum_errors),
        "map50_95_passed": float(metrics.get("map50_95", float("nan"))) >= REFERENCE_CONFIG["minimum_test_map50_95"],
        "class_ap50_passed": expected_classes.issubset(class_values)
        and all(class_values[name] >= REFERENCE_CONFIG["minimum_class_ap50"] for name in expected_classes),
    }


# ---------------------------------------------------------------- error analysis on the test split
REFERENCE_SPLITS = {"train": 240, "val": 24, "test": 64}
ERROR_THRESHOLDS = (0.25, 0.6)
MATCH_IOU = 0.5
CLASS_NAMES = ("helmet", "vest")


def box_iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = ((first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1])
             - inter)
    return inter / union if union > 0 else 0.0


def match_frame(truth: list[tuple[int, tuple[float, ...]]], predictions: list[tuple[int, float, tuple[float, ...]]],
                conf: float, iou: float = MATCH_IOU) -> dict[str, list[int]]:
    """Greedy, class-aware matching as in detection metrics: the most confident prediction first."""
    kept = sorted((index for index, row in enumerate(predictions) if row[1] >= conf),
                  key=lambda index: -predictions[index][1])
    used: set[int] = set()
    tp: list[int] = []
    fp: list[int] = []
    for index in kept:
        class_id, _, box = predictions[index]
        best, best_iou = None, iou
        for truth_index, (truth_class, truth_box) in enumerate(truth):
            if truth_index in used or truth_class != class_id:
                continue
            value = box_iou(box, truth_box)
            if value >= best_iou:
                best, best_iou = truth_index, value
        if best is None:
            fp.append(index)
        else:
            used.add(best)
            tp.append(index)
    return {"tp": tp, "fp": fp, "fn": [index for index in range(len(truth)) if index not in used]}


def error_analysis(frames: list[dict[str, Any]], thresholds: tuple[float, ...] = ERROR_THRESHOLDS) -> dict[str, Any]:
    """Count TP/FP/FN per class at each confidence threshold over all test frames."""
    totals: dict[str, Any] = {}
    per_frame: list[dict[str, Any]] = []
    for frame in frames:
        per_frame.append({"name": frame["name"], "objects": len(frame["truth"])})
    for threshold in thresholds:
        key = f"{threshold:g}"
        counts = {name: {"tp": 0, "fp": 0, "fn": 0} for name in CLASS_NAMES}
        for frame, row in zip(frames, per_frame):
            matched = match_frame(frame["truth"], frame["predictions"], threshold)
            for kind in ("tp", "fp"):
                for index in matched[kind]:
                    counts[CLASS_NAMES[frame["predictions"][index][0]]][kind] += 1
            for index in matched["fn"]:
                counts[CLASS_NAMES[frame["truth"][index][0]]]["fn"] += 1
            row[key] = {"fp": len(matched["fp"]), "fn": len(matched["fn"])}
        summary = {kind: sum(counts[name][kind] for name in CLASS_NAMES) for kind in ("tp", "fp", "fn")}
        totals[key] = {**summary, "classes": counts}
    return {"iou": MATCH_IOU, "thresholds": totals, "frames": per_frame}


def pick_examples(analysis: dict[str, Any], thresholds: tuple[float, ...] = ERROR_THRESHOLDS) -> dict[str, str]:
    """Frames that show the conf trade-off: a false alarm the higher threshold removes, a miss it adds."""
    low, high = (f"{value:g}" for value in thresholds)
    frames = analysis["frames"]
    picks: dict[str, str] = {}
    removed = [row for row in frames if row[low]["fp"] > row[high]["fp"]]
    if removed:
        picks["false_positive"] = max(removed, key=lambda row: (row[low]["fp"] - row[high]["fp"], row["objects"]))["name"]
    added = [row for row in frames if row[high]["fn"] > row[low]["fn"] and row["name"] not in picks.values()]
    if added:
        picks["false_negative"] = max(added, key=lambda row: (row[high]["fn"] - row[low]["fn"], row["objects"]))["name"]
    return picks


def read_truth(label_path: Path, image_size: int) -> list[tuple[int, tuple[float, ...]]]:
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        xc, yc, width, height = (float(value) * image_size for value in parts[1:])
        rows.append((class_id, (xc - width / 2, yc - height / 2, xc + width / 2, yc + height / 2)))
    return rows


def render_example(image_path: Path, frame: dict[str, Any], out_path: Path,
                   thresholds: tuple[float, ...] = ERROR_THRESHOLDS, zoom: int = 4) -> None:
    """Side-by-side panels per threshold: green TP, red FP, orange dashed FN (missed ground truth)."""
    from PIL import Image, ImageDraw

    source = Image.open(image_path).convert("RGB")
    size = source.width * zoom
    header = 18
    sheet = Image.new("RGB", (size * len(thresholds) + 8 * (len(thresholds) - 1), size + header), "white")
    for column, threshold in enumerate(thresholds):
        panel = source.resize((size, size), Image.NEAREST)
        draw = ImageDraw.Draw(panel)
        matched = match_frame(frame["truth"], frame["predictions"], threshold)
        for index in matched["fn"]:
            x1, y1, x2, y2 = (value * zoom for value in frame["truth"][index][1])
            for start in range(int(x1), int(x2), 6):
                draw.line((start, y1, min(start + 3, x2), y1), fill=(255, 140, 0), width=2)
                draw.line((start, y2, min(start + 3, x2), y2), fill=(255, 140, 0), width=2)
            for start in range(int(y1), int(y2), 6):
                draw.line((x1, start, x1, min(start + 3, y2)), fill=(255, 140, 0), width=2)
                draw.line((x2, start, x2, min(start + 3, y2)), fill=(255, 140, 0), width=2)
        for kind, color in (("tp", (20, 170, 60)), ("fp", (220, 30, 40))):
            for index in matched[kind]:
                class_id, confidence, box = frame["predictions"][index]
                x1, y1, x2, y2 = (value * zoom for value in box)
                draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
                label = f"{CLASS_NAMES[class_id]} {confidence:.2f}"
                left_x, top_y = x1, max(0, y1 - 12) if kind == "tp" else min(size - 12, y2 + 1)
                draw.rectangle((left_x, top_y, left_x + 6 * len(label) + 3, top_y + 11), fill=(255, 255, 255))
                draw.text((left_x + 2, top_y), label, fill=color)
        left = column * (size + 8)
        sheet.paste(panel, (left, header))
        ImageDraw.Draw(sheet).text((left + 4, 3), f"conf = {threshold:g}   green TP · red FP · orange dashes FN",
                                   fill=(0, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)


def analyze_errors(model: Any, dataset: Path, output: Path, device: str) -> dict[str, Any]:
    """Predict once at a low threshold, then compare the test frames with their labels at each threshold."""
    images = sorted((dataset / "test" / "images").glob("*.jpg"), key=lambda path: int(path.stem.split("_")[-1]))
    size = int(REFERENCE_CONFIG["imgsz"])
    frames: list[dict[str, Any]] = []
    for image_path in images:
        result = model.predict(source=str(image_path), imgsz=size, conf=0.01, device=device, verbose=False)[0]
        predictions = []
        if result.boxes is not None:
            for class_id, confidence, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                                 result.boxes.xyxy.tolist()):
                predictions.append((int(class_id), float(confidence), tuple(float(value) for value in box)))
        truth = read_truth(dataset / "test" / "labels" / f"{image_path.stem}.txt", size)
        frames.append({"name": image_path.name, "truth": truth, "predictions": predictions})
    analysis = error_analysis(frames)
    picks = pick_examples(analysis)
    examples = {}
    by_name = {frame["name"]: frame for frame in frames}
    for kind, name in picks.items():
        target = output / "examples" / f"reference_{kind}.jpg"
        render_example(dataset / "test" / "images" / name, by_name[name], target)
        examples[kind] = {"frame": name, "image": target.relative_to(output).as_posix()}
    analysis["examples"] = examples
    return analysis


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested in {"0", "cuda", "cuda:0"}:
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA requested as device={requested!r}, but this Python has no available CUDA")
        return "0"
    if requested != "cpu":
        raise ValueError("--device must be auto, cpu, 0, or cuda:0")
    return "cpu"


def _environment(device: str) -> dict[str, Any]:
    import torch
    import ultralytics

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device != "cpu" else "CPU",
        "ultralytics": ultralytics.__version__,
    }


def build(output: Path, learn_root: Path, device_request: str) -> dict[str, Any]:
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a fresh directory to preserve prior artifacts: {output}")
    device = _resolve_device(device_request)
    output.mkdir(parents=True)
    started = time.time()
    dataset_root = output / "data"
    dataset = write_yolo_split_dataset(dataset_root, name="reference", profile="reference",
                                       split_counts=REFERENCE_SPLITS, seed=int(REFERENCE_CONFIG["seed"]))
    dataset_manifest_path = dataset / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    source_weights = prefetch_learn_model("yolo11n.pt", learn_root)
    pinned = PINNED_MODELS["yolo11n.pt"]
    if sha256_file(source_weights) != pinned["sha256"]:
        raise ValueError("Pinned YOLO11n checkpoint checksum does not match the model registry")

    from ultralytics import YOLO

    training_dir = output / "training"
    training_dir.mkdir()
    log_path = output / "training.log"
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8", buffering=1) as log_stream:
        sys.stdout = _Tee(original_stdout, log_stream)  # type: ignore[assignment]
        sys.stderr = _Tee(original_stderr, log_stream)  # type: ignore[assignment]
        try:
            model = YOLO(str(source_weights))
            train_results = model.train(
                data=str(dataset / "data.yaml"),
                imgsz=int(REFERENCE_CONFIG["imgsz"]),
                epochs=int(REFERENCE_CONFIG["epochs"]),
                batch=int(REFERENCE_CONFIG["batch"]),
                seed=int(REFERENCE_CONFIG["seed"]),
                deterministic=True,
                workers=0,
                device=device,
                patience=0,
                project=str(training_dir),
                name="reference",
                exist_ok=False,
                save=True,
                plots=True,
                verbose=True,
            )
            del train_results
            best_path = Path(model.trainer.best).resolve()
            if not best_path.is_file():
                raise FileNotFoundError(f"Training did not produce best.pt: {best_path}")

            checkpoint_dir = output / "checkpoint"
            checkpoint_dir.mkdir()
            checkpoint_path = checkpoint_dir / "smartrain-learn-reference.pt"
            shutil.copy2(best_path, checkpoint_path)

            test_model = YOLO(str(checkpoint_path))
            test_results = test_model.val(
                data=str(dataset / "data.yaml"),
                split="test",
                imgsz=int(REFERENCE_CONFIG["imgsz"]),
                device=device,
                plots=True,
                project=str(output / "evaluation"),
                name="test",
                exist_ok=True,
                verbose=True,
            )
            metrics = summarize_test_metrics(test_results, test_model.names)
            errors = analyze_errors(test_model, dataset, output, device)
            del test_model, model
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

    return _write_report(output, dataset, dataset_manifest, checkpoint_path, source_weights, device,
                         metrics, errors, started, time.time() - started)


def _write_report(output: Path, dataset: Path, dataset_manifest: dict[str, Any], checkpoint_path: Path,
                  source_weights: Path, device: str, metrics: dict[str, Any], errors: dict[str, Any],
                  started: float, elapsed_seconds: float) -> dict[str, Any]:
    import csv

    pinned = PINNED_MODELS["yolo11n.pt"]
    if sha256_file(source_weights) != pinned["sha256"]:
        raise ValueError("Pinned YOLO11n checkpoint checksum does not match the model registry")
    dataset_manifest_path = dataset / "dataset_manifest.json"
    training_csv = output / "training" / "reference" / "results.csv"
    training_log = output / "training.log"
    with training_csv.open(encoding="utf-8-sig", newline="") as stream:
        training_rows = list(csv.DictReader(stream))
    if not training_rows:
        raise ValueError("Training results.csv contains no epochs")
    try:
        training_elapsed = float(training_rows[-1]["time"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Training results.csv has no numeric elapsed time") from exc
    if not math.isfinite(training_elapsed) or training_elapsed <= 0:
        raise ValueError("Training results.csv elapsed time is not finite and positive")
    acceptance = acceptance_result(metrics, errors)
    passed = all(acceptance[key] for key in ACCEPTANCE_KEYS)
    result = {
        "schema_version": 1,
        "unit_id": "yolo_01_overview",
        "artifact_type": "course_reference_checkpoint",
        "created_at_epoch": started,
        "elapsed_seconds": elapsed_seconds,
        "environment": _environment(device),
        "training": REFERENCE_CONFIG,
        "training_result": {
            "epochs_completed": len(training_rows),
            "elapsed_seconds": training_elapsed,
            "results_csv": training_csv.relative_to(output).as_posix(),
            "results_csv_sha256": sha256_file(training_csv),
            "log": training_log.relative_to(output).as_posix(),
            "log_sha256": sha256_file(training_log),
        },
        "dataset": {
            "path": dataset.relative_to(output).as_posix(),
            "generator_version": GENERATOR_VERSION,
            "seed": int(REFERENCE_CONFIG["seed"]),
            "profile": dataset_manifest["profile"],
            "split_counts": dataset_manifest["split_counts"],
            "class_counts": dataset_manifest["class_counts"],
            "manifest_sha256": sha256_file(dataset_manifest_path),
        },
        "source_checkpoint": {
            "name": "yolo11n.pt",
            "version": pinned["version"],
            "url": pinned["url"],
            "sha256": pinned["sha256"],
            "license": pinned["license"],
        },
        "checkpoint": {
            "path": checkpoint_path.relative_to(output).as_posix(),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": sha256_file(checkpoint_path),
        },
        "test_metrics": metrics,
        "test_objects": dataset_manifest["class_counts"]["test"],
        "test_errors": errors,
        "acceptance": acceptance,
        "accepted": passed,
    }
    report_path = output / "reference-manifest.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "test-report.json").write_text(
        json.dumps({"metrics": metrics, "test_frames": dataset_manifest["split_counts"]["test"],
                    "test_objects": dataset_manifest["class_counts"]["test"], "errors": errors,
                    "acceptance": acceptance, "accepted": passed},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Reference checkpoint: {checkpoint_path}")
    print(f"Independent test mAP50: {metrics['map50']:.4f}; mAP50-95: {metrics['map50_95']:.4f}")
    for threshold, row in errors["thresholds"].items():
        print(f"conf={threshold}: TP {row['tp']}, FP {row['fp']}, FN {row['fn']}")
    for class_name, class_metrics in metrics["classes"].items():
        print(f"Test AP50 {class_name}: {class_metrics['ap50']:.4f}")
    print("Acceptance: " + ("PASSED" if passed else "FAILED; fix data/training, retune the band only with the scene"))
    print(f"Manifest: {report_path}")
    return result


def evaluate_existing(output: Path, learn_root: Path, device_request: str) -> dict[str, Any]:
    """Finish test evaluation/reporting from an already trained reference run."""
    import csv

    import yaml
    from ultralytics import YOLO

    output = output.expanduser().resolve()
    if not output.is_dir():
        raise FileNotFoundError(f"Reference build directory not found: {output}")
    dataset = output / "data" / "reference"
    manifest_path = dataset / "dataset_manifest.json"
    training_dir = output / "training" / "reference"
    log_path = output / "training.log"
    checkpoint_path = output / "checkpoint" / "smartrain-learn-reference.pt"
    source_weights = prefetch_learn_model("yolo11n.pt", learn_root)
    pinned = PINNED_MODELS["yolo11n.pt"]
    if not manifest_path.is_file() or not checkpoint_path.is_file() or not log_path.is_file():
        raise FileNotFoundError("Expected dataset manifest, training log, and copied checkpoint in the existing output")
    if sha256_file(source_weights) != pinned["sha256"]:
        raise ValueError("Pinned YOLO11n checkpoint checksum does not match the model registry")
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (dataset_manifest.get("profile") != REFERENCE_CONFIG["dataset_profile"]
            or dataset_manifest.get("split_counts") != REFERENCE_SPLITS
            or int(dataset_manifest.get("generator_version", -1)) != GENERATOR_VERSION):
        raise ValueError("Existing dataset does not match the pinned Learn reference data")
    args_path = training_dir / "args.yaml"
    results_path = training_dir / "results.csv"
    args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    with results_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for key in ("imgsz", "epochs", "batch", "seed"):
        if int(args.get(key, -1)) != int(REFERENCE_CONFIG[key]):
            raise ValueError(f"Training args.yaml has {key}={args.get(key)!r}; expected {REFERENCE_CONFIG[key]}")
    if len(rows) != int(REFERENCE_CONFIG["epochs"]):
        raise ValueError(f"Training results.csv has {len(rows)} epochs; expected {REFERENCE_CONFIG['epochs']}")
    device = _resolve_device(device_request)
    started = time.time()
    test_model = YOLO(str(checkpoint_path))
    test_results = test_model.val(
        data=str(dataset / "data.yaml"), split="test", imgsz=int(REFERENCE_CONFIG["imgsz"]),
        device=device, plots=True, project=str(output / "evaluation"), name="test", exist_ok=True, verbose=True,
    )
    metrics = summarize_test_metrics(test_results, test_model.names)
    errors = analyze_errors(test_model, dataset, output, device)
    del test_model
    try:
        training_elapsed = float(rows[-1]["time"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Training results.csv has no numeric elapsed time") from exc
    if not math.isfinite(training_elapsed) or training_elapsed <= 0:
        raise ValueError("Training results.csv elapsed time is not finite and positive")
    training_started = log_path.stat().st_mtime - training_elapsed
    result = _write_report(output, dataset, dataset_manifest, checkpoint_path, source_weights, device,
                           metrics, errors, training_started, training_elapsed + (time.time() - started))
    result["evaluation_recovered_at_epoch"] = time.time()
    (output / "reference-manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("verification-artifacts/learn-reaudit/reference-model"))
    parser.add_argument("--learn-root", type=Path, default=None,
                        help="Learn root for the shared pinned model cache (defaults to SMART_TRAIN_LEARN_ROOT or ./SmarTrain-Learn)")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, or cuda:0")
    parser.add_argument("--evaluate-existing", action="store_true",
                        help="Evaluate and report an already trained output directory without retraining")
    args = parser.parse_args(argv)
    configured_root = args.learn_root or Path(os.environ.get("SMART_TRAIN_LEARN_ROOT") or "SmarTrain-Learn")
    try:
        result = (evaluate_existing(args.output, configured_root, args.device) if args.evaluate_existing
                  else build(args.output, configured_root, args.device))
    except Exception as exc:  # noqa: BLE001 - command returns a concise authoring diagnostic
        print(f"[ERROR] Reference model build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
