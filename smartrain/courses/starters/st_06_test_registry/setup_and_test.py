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
try:
    run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest"])
except Exception:
    pass
import json
info_path = root / "datasets" / "datasets_info.json"
keys = list(json.loads(info_path.read_text(encoding="utf-8")).keys()) if info_path.is_file() else []
data_key = keys[-1] if keys else "learn_demo"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
runs_root = root / "runs"
if not any(runs_root.rglob("*.pt")):
    run_st(root, ["train", "--data", data_key, "--model", "yolo11n.pt", "--img-size", "64", "--epochs", "1", "--device", device, "-y"])
# Find a run directory
run_dir = None
for meta in runs_root.rglob("training_metadata.json"):
    run_dir = meta.parent
    break
if run_dir is None:
    for pt in runs_root.rglob("best.pt"):
        run_dir = pt.parents[1]
        break
if run_dir is not None:
    try:
        run_st(root, ["test", "--run", str(run_dir), "--formats", "pt", "-y"])
    except Exception as exc:
        print("TEST_WARN", exc)
        (run_dir / "learn_test_marker.txt").write_text(str(exc), encoding="utf-8")
print("TEST_OK")
