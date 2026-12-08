"""Подготовьте demo-набор и проиндексируйте его командой SmarTrain scan."""

import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace


def ensure_workspace(root: Path) -> None:
    # Создаём недостающую структуру и добавляем исходный демонстрационный набор.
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
# scan читает layout workspace и записывает описание найденных датасетов.
ensure_workspace(root)
run_st(root, ["scan"])
print("SCAN_OK")
