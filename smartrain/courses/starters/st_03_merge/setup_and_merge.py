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
    # Все команды CLI выполняются в изолированном workspace текущей попытки.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(root))

root = Path(__file__).resolve().parent
# Сначала создаём workspace и его индекс, затем объединяем выбранные классы.
ensure_workspace(root)
run_st(root, ["scan"])
# Merge создаёт отдельный набор datasets/merged_demo только с выбранными классами.
# learn-edit:classes ИЗМЕНИТЬ: список --classes задаёт состав и порядок классов нового набора (ID = позиция в списке).
CLASSES = "helmet,vest"
print(f"MERGE_CLASSES={CLASSES}", flush=True)
run_st(root, ["merge", "--dataset", "learn_demo", "--classes", CLASSES, "--output-name", "merged_demo"])
merged_yaml = root / "datasets" / "merged_demo" / "data.yaml"
# Проверяем файл набора и показываем его настройки для разбора результата.
if not merged_yaml.is_file():
    raise RuntimeError("merge did not create datasets/merged_demo/data.yaml")
print(merged_yaml.read_text(encoding="utf-8"))
print("MERGE_OK")
