"""Подготовьте demo-набор и проиндексируйте его командой SmarTrain scan."""

import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace

DATASET_NAME = "learn_demo"  # learn-edit:dataset_name ИЗМЕНИТЬ: в задании на перенос укажите learn_transfer.


def ensure_workspace(root: Path, dataset_name: str) -> None:
    # Создаём недостающую структуру и добавляем исходный демонстрационный набор.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    deploy_workspace(str(root))
    seed_demo_into_workspace(root, force=False, dataset_name=dataset_name)


def run_st(root: Path, argv: list[str]) -> None:
    # Запускаем установленный CLI тем же интерпретатором, где открыт курс.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(root))

root = Path(__file__).resolve().parent
# Подготовка создаёт рабочие папки и индексируемый набор, если их ещё нет.
ensure_workspace(root, DATASET_NAME)
# scan читает layout workspace и записывает описание найденных датасетов.
run_st(root, ["scan"])
print(f"SCAN_DATASET={DATASET_NAME}")
print("SCAN_OK")

# Записываем извлечённые поля, чтобы можно было сравнить их с исходным индексом.
import json

from solution import read_dataset

row = read_dataset(root / "datasets/datasets_info.json", DATASET_NAME)
(root / "scan_answer.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
print(row)
