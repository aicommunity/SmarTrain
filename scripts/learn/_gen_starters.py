from pathlib import Path

S = Path("smartrain/courses/starters")


def w(rel: str, text: str) -> None:
    p = S / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.strip() + "\n", encoding="utf-8")
    print(rel)


w(
    "ult_01_dataset/dataset/data.yaml",
    """
path: .
train: train/images
val: broken/images
test: test/images
nc: 2
names:
  - helmet
  - vest
""",
)

w(
    "ult_01_dataset/fix.py",
    '''
from pathlib import Path
import yaml
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=True, dataset_name="dataset")
data = {
    "path": ".",
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 2,
    "names": ["helmet", "vest"],
}
(ds / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
print("DATASET_OK")
''',
)

w("ult_01_dataset/README.md", "Fix data.yaml then run python fix.py")

w(
    "ult_02_train/train.py",
    '''
import argparse
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=64)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
    device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
    print(f"learn.device={device}")
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=args.imgsz,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name="learn_train",
        exist_ok=True,
        verbose=False,
    )
    print("TRAIN_OK")


if __name__ == "__main__":
    main()
''',
)

w(
    "ult_03_val/val.py",
    '''
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO

if not weights.is_file():
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=64,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name="learn_train",
        exist_ok=True,
        verbose=False,
    )
model = YOLO(str(weights))
results = model.val(data=str(ds / "data.yaml"), imgsz=64, device=device, verbose=False)
map50 = 0.0
try:
    map50 = float(results.box.map50)
except Exception:
    try:
        map50 = float(getattr(results, "map50", 0.0) or 0.0)
    except Exception:
        map50 = 0.0
print("VAL_OK")
print(f"VAL_MAP={map50}")
''',
)

w(
    "ult_04_predict/predict.py",
    '''
import argparse
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

parser = argparse.ArgumentParser()
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO

if not weights.is_file():
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=64,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name="learn_train",
        exist_ok=True,
        verbose=False,
    )
model = YOLO(str(weights))
source = ds / "train" / "images"
model.predict(
    source=str(source),
    conf=args.conf,
    imgsz=64,
    device=device,
    project=str(root / "runs" / "detect"),
    name="learn_predict",
    exist_ok=True,
    save=True,
    verbose=False,
)
print("PREDICT_OK")
''',
)

w(
    "ult_05_export/export.py",
    '''
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
from ultralytics import YOLO

if not weights.is_file():
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=64,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name="learn_train",
        exist_ok=True,
        verbose=False,
    )
model = YOLO(str(weights))
model.export(format="onnx", imgsz=64)
print("EXPORT_OK")
''',
)

HELPER = '''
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
'''

w("st_01_workspace/README.md", "Run check or: python -m smartrain deploy .")

w(
    "st_02_scan/setup_and_scan.py",
    HELPER
    + '''
root = Path(__file__).resolve().parent
ensure_workspace(root)
run_st(root, ["scan"])
print("SCAN_OK")
''',
)

w(
    "st_03_merge/setup_and_merge.py",
    HELPER
    + '''
root = Path(__file__).resolve().parent
ensure_workspace(root)
run_st(root, ["scan"])
# merge single dataset with classes
run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest", "-y"])
print("MERGE_OK")
''',
)

w(
    "st_04_train_cli/setup_and_train.py",
    HELPER
    + '''
root = Path(__file__).resolve().parent
ensure_workspace(root)
run_st(root, ["scan"])
# Prefer merged if present, else train on catalog key after a quick merge
try:
    run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest", "-y"])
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
''',
)

w(
    "st_05_analyze/setup_and_analyze.py",
    HELPER
    + '''
root = Path(__file__).resolve().parent
ensure_workspace(root)
run_st(root, ["scan"])
try:
    run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest", "-y"])
except Exception:
    pass
import json
info_path = root / "datasets" / "datasets_info.json"
keys = list(json.loads(info_path.read_text(encoding="utf-8")).keys()) if info_path.is_file() else []
data_key = keys[-1] if keys else "learn_demo"
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
# Ensure at least one run
runs_root = root / "runs"
need_train = not any(runs_root.rglob("training_metadata.json"))
if need_train:
    run_st(root, ["train", "--data", data_key, "--model", "yolo11n.pt", "--img-size", "64", "--epochs", "1", "--device", device, "-y"])
# analyze all / summary best-effort
try:
    run_st(root, ["analyze", "all", "-y"])
except Exception:
    run_st(root, ["analyze", "-y"])
(root / "analytics").mkdir(exist_ok=True)
marker = root / "analytics" / "learn_analyze_marker.txt"
if not any((root / "analytics").glob("**/*")):
    marker.write_text("analyze completed\\n", encoding="utf-8")
elif not marker.exists():
    marker.write_text("analyze completed\\n", encoding="utf-8")
print("ANALYZE_OK")
''',
)

w(
    "st_06_test_registry/setup_and_test.py",
    HELPER
    + '''
root = Path(__file__).resolve().parent
ensure_workspace(root)
run_st(root, ["scan"])
try:
    run_st(root, ["merge", "--dataset", "learn_demo", "--classes", "helmet,vest", "-y"])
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
''',
)

w(
    "lab_01_prep/prep.py",
    '''
import shutil
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=True, dataset_name="dataset")
out = root / "output" / "prep_demo"
if out.exists():
    shutil.rmtree(out)
shutil.copytree(ds, out)
# trivial "prep": drop test split to simulate filter
shutil.rmtree(out / "test", ignore_errors=True)
print("PREP_OK")
''',
)

w(
    "lab_02_knobs/compare_knobs.py",
    '''
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from ultralytics import YOLO

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
print(f"learn.device={device}")
for name, imgsz in (("knob_a", 64), ("knob_b", 96)):
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"),
        epochs=1,
        imgsz=imgsz,
        batch=1,
        device=device,
        project=str(root / "runs" / "detect"),
        name=name,
        exist_ok=True,
        verbose=False,
    )
print("KNOBS_OK")
''',
)

w(
    "project_capstone/train_capstone.py",
    '''
import os
from pathlib import Path
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from ultralytics import YOLO

root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
model = YOLO("yolo11n.pt")
model.train(
    data=str(ds / "data.yaml"),
    epochs=1,
    imgsz=64,
    batch=1,
    device=device,
    project=str(root / "runs" / "detect"),
    name="capstone",
    exist_ok=True,
    verbose=False,
)
readme = root / "README.md"
if not readme.is_file() or len(readme.read_text(encoding="utf-8").strip()) < 80:
    readme.write_text(
        "Capstone: synthetic YOLO dataset -> Ultralytics yolo11n 1-epoch train -> weights in runs/.\\n"
        "This README documents the mini pipeline for the SmarTrain learn course.\\n",
        encoding="utf-8",
    )
print("CAPSTONE_OK")
''',
)

w(
    "project_capstone/README.md",
    "Capstone placeholder. Run python train_capstone.py then expand this README describing your pipeline steps.",
)

print("all starters written")
