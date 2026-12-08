"""Подготовьте обученный запуск и сформируйте таблицу его аналитики."""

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


def has_successful_run(root: Path) -> bool:
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (data.get("status", {}).get("training", {}).get("success") is True
                and any(metadata_path.parent.rglob("*.pt"))):
            return True
    return False


root = Path(__file__).resolve().parent
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
# Analyze работает с результатами запуска, поэтому сначала подготовим индекс.
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")
run_st(root, ["scan"])
if not has_successful_run(root):
    device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
    run_st(root, [
        "train", "--data", "learn_demo", "--model", "yolo11n.pt",
        "--img-size", "64", "--epochs", "1", "--device", device, "-y",
    ])
if not has_successful_run(root):
    raise RuntimeError("no successful training run is available for analysis")

# Экспортируем сводную таблицу в каталог analytics учебного workspace.
report = root / "analytics" / "runs_summary.csv"
report.parent.mkdir(parents=True, exist_ok=True)
run_st(root, ["analyze", "export-table", "-o", str(report)])
if not report.is_file() or report.stat().st_size == 0:
    raise RuntimeError("analyze export-table did not create analytics/runs_summary.csv")
print("ANALYZE_OK")
