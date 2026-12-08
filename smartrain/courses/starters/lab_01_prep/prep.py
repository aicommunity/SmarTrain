"""Создайте подготовленную копию датасета и сохраните отчёт balance."""

import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace

root = Path(__file__).resolve().parent
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
deploy_workspace(str(root))
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")

# Сначала сканируем исходник, затем создаём сбалансированный набор для эксперимента.
for args in (
    ["scan"],
    ["balance", "--dataset", "learn_demo", "--strategy", "copy", "--output-name", "prep_demo",  # ИЗМЕНИТЬ: выберите стратегию и имя результата
     "--emit-balance-report", "--seed", "23"],
):
    command = [sys.executable, "-m", "smartrain", *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=root, env=os.environ.copy(), check=True)

result = root / "datasets" / "prep_demo" / "data.yaml"
if not result.is_file():
    raise RuntimeError("balance did not create datasets/prep_demo/data.yaml")
print("PREP_OK")
