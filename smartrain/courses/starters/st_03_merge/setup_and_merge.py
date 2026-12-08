"""Сканируйте demo-набор и соберите новый набор из выбранных классов."""

import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace


def ensure_workspace(root: Path) -> None:
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    deploy_workspace(str(root))
    seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")


def run_st(root: Path, argv: list[str]) -> None:
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(root))

root = Path(__file__).resolve().parent
# Сначала создаём workspace и его индекс, затем объединяем выбранные классы.
ensure_workspace(root)
run_st(root, ["scan"])
# Merge the indexed dataset into a distinct dataset with the selected classes.
run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest"])  # ИЗМЕНИТЬ: выберите классы для merged dataset
configs = list((root / "datasets").glob("**/data.yaml"))
if not configs:
    raise RuntimeError("merge did not create a dataset/data.yaml")
print("MERGE_OK")
