"""Prepare two comparable training runs and export their analysis table."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace
from smartrain.services.datasets.dataset_hash import calculate_dataset_hash


IMAGE_SIZES = (64, 96)


def run_st(root: Path, argv: list[str]) -> None:
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_runs_by_imgsz(root: Path, dataset_hash: str) -> dict[int, Path]:
    """Find successful learn_demo runs with real weights and recorded parameters."""
    found: dict[int, list[tuple[str, Path]]] = {size: [] for size in IMAGE_SIZES}
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, dict):
            continue
        status = metadata.get("status") or {}
        training = status.get("training") if isinstance(status, dict) else {}
        training_info = metadata.get("training_info") or {}
        dataset = training_info.get("dataset") if isinstance(training_info, dict) else {}
        hyperparameters = training_info.get("hyperparameters") if isinstance(training_info, dict) else {}
        if (not isinstance(training, dict) or training.get("success") is not True
                or not isinstance(dataset, dict) or dataset.get("name") != "learn_demo"
                or dataset.get("hash") != dataset_hash
                or not isinstance(hyperparameters, dict)):
            continue
        try:
            size = int(hyperparameters.get("image_size"))
        except (TypeError, ValueError):
            continue
        if size not in found or not any(metadata_path.parent.rglob("*.pt")):
            continue
        args_paths = [
            path for path in metadata_path.parent.rglob("args.yaml")
            if "tests" not in path.relative_to(metadata_path.parent).parts
        ]
        if not args_paths:
            continue
        try:
            args_data = yaml.safe_load(args_paths[0].read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        summary = training_info.get("ultralytics_train") or {}
        if args_data.get("imgsz") != size or not isinstance(summary, dict) or summary.get("imgsz") != size:
            continue
        started = ((metadata.get("timestamps") or {}).get("training") or {}).get("start") or ""
        found[size].append((str(started), metadata_path.parent))
    return {size: sorted(runs, key=lambda item: item[0])[-1][1]
            for size, runs in found.items() if runs}


root = Path(__file__).resolve().parent
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")
run_st(root, ["scan"])
dataset_hash = calculate_dataset_hash(root / "datasets" / "learn_demo")

# Keep the dataset fixed and vary only imgsz. Existing runs are declared inputs;
# on the first pass, create whichever comparison run is still missing.
runs_by_imgsz = successful_runs_by_imgsz(root, dataset_hash)
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
for image_size in IMAGE_SIZES:
    if image_size in runs_by_imgsz:
        continue
    print(f"ANALYZE_PREPARE_RUN=imgsz_{image_size} device={device} epochs=1", flush=True)
    run_st(root, [
        "train", "--data", "learn_demo", "--model", "yolo11n.pt",
        "--img-size", str(image_size), "--epochs", "1", "--device", device, "-y",
    ])
    runs_by_imgsz = successful_runs_by_imgsz(root, dataset_hash)

missing = [size for size in IMAGE_SIZES if size not in runs_by_imgsz]
if missing:
    raise RuntimeError(f"Не найдены успешные run с размером входа: {missing}")
report = root / "analytics" / "runs_summary.csv"
report.parent.mkdir(parents=True, exist_ok=True)
run_st(root, ["analyze", "export-table", "-o", str(report)])
if not report.is_file() or report.stat().st_size == 0:
    raise RuntimeError("analyze export-table did not create analytics/runs_summary.csv")

comparison = {
    f"imgsz_{size}": run_dir.relative_to(root).as_posix()
    for size, run_dir in sorted(runs_by_imgsz.items())
}
(report.parent / "comparison_runs.json").write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("ANALYZE_COMPARISON_OK")
