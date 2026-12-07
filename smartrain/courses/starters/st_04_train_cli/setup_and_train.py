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
ensure_workspace(root)
run_st(root, ["scan"])
# Prefer merged if present, else train on catalog key after a quick merge
try:
    run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest"])
except Exception:
    pass
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
# Discover a dataset key under datasets/
import json
info_path = root / "datasets" / "datasets_info.json"
keys = []
if info_path.is_file():
    keys = list(json.loads(info_path.read_text(encoding="utf-8")).keys())
data_key = keys[-1] if keys else "learn_demo"
run_st(root, ["train", "--data", data_key, "--model", "yolo11n.pt", "--img-size", "64", "--epochs", "1", "--device", device, "-y"])
print("TRAIN_CLI_OK")
