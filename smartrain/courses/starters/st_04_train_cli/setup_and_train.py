"""Подготовьте данные и обучите модель через CLI SmarTrain."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights


def run_st(root: Path, argv: list[str]) -> None:
    # CLI запускается текущим Python и получает корень именно этой учебной попытки.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_training_run(root: Path) -> bool:
    # Ищем итог по metadata и реальным весам; маркера stdout самого по себе недостаточно.
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        success = data.get("status", {}).get("training", {}).get("success")
        if success is True and any(metadata_path.parent.rglob("*.pt")):
            return True
    return False


root = Path(__file__).resolve().parent
# Параметр доступен и в аргументах, и в сохранённой metadata запуска.
parser = argparse.ArgumentParser()
# learn-edit:imgsz ИЗМЕНИТЬ: для переноса задайте 96 вместо базового значения 64.
parser.add_argument("--img-size", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution(training=True)
# Создаём конфигурацию workspace и фиксированный учебный датасет до обучения.
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
# Подготовьте данные и их индекс до запуска команды train.
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")
run_st(root, ["scan"])

device = execution["device"]
# Печатаем выбранный профиль и параметр, чтобы результат было легко сопоставить с args.yaml.
print(f"LEARN_PROFILE={execution['id']} TRAIN_IMAGES={execution['train_images']} EPOCHS={execution['epochs']} DEVICE={device}", flush=True)
print(f"LEARN_IMG_SIZE={args.img_size}", flush=True)
run_st(root, [
    "train", "--data", "learn_demo", "--model", starting_weights(execution),
    *(["--batch", "4"] if device == "cpu" else []),
    "--img-size", str(args.img_size), "--epochs", str(execution["epochs"]), "--device", device, "-y",
])
if not successful_training_run(root):
    raise RuntimeError("CLI train did not create a successful run with best.pt")
print("TRAIN_CLI_OK")
