"""Найдите успешный запуск, выполните тест модели и проверьте его метрики."""

import json
import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace


def run_st(root: Path, argv: list[str]) -> None:
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_run_dirs(root: Path) -> list[Path]:
    result = []
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (data.get("status", {}).get("training", {}).get("success") is True
                and any(metadata_path.parent.rglob("*.pt"))):
            result.append(metadata_path.parent)
    return result


root = Path(__file__).resolve().parent
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")
run_st(root, ["scan"])
runs = successful_run_dirs(root)
if not runs:
    device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
    run_st(root, [
        "train", "--data", "learn_demo", "--model", "yolo11n.pt",
        "--img-size", "64", "--epochs", "1", "--device", device, "-y",
    ])
    runs = successful_run_dirs(root)
if not runs:
    raise RuntimeError("no successful training run with a model checkpoint is available for test")

run_dir = runs[-1]
run_st(root, ["test", "--run", str(run_dir), "--formats", "pt", "-y"])  # НАСТРОИТЬ: выберите формат checkpoint
metrics = list(run_dir.rglob("test_metrics*.csv"))
if not metrics or not any(path.stat().st_size > 0 for path in metrics):
    raise RuntimeError("test completed without non-empty test_metrics CSV")
print("TEST_OK")
