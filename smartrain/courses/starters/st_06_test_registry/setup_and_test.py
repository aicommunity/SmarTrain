"""Найдите успешный запуск, выполните тест модели и проверьте его метрики."""

import json
import os
import subprocess
import sys
from pathlib import Path

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace

# ИЗМЕНИТЬ: после практики включите продвижение проверенного run в models/.
PROMOTE_TO_REGISTRY = False


def run_st(root: Path, argv: list[str]) -> None:
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_run_dirs(root: Path) -> list[Path]:
    result = []
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        status = data.get("status") or {}
        training = status.get("training") if isinstance(status, dict) else {}
        if (isinstance(data, dict) and isinstance(training, dict) and training.get("success") is True
                and any(path.is_file() for path in metadata_path.parent.rglob("*.pt")
                        if "tests" not in path.relative_to(metadata_path.parent).parts)):
            timestamps = data.get("timestamps")
            training_times = timestamps.get("training") if isinstance(timestamps, dict) else {}
            started = (training_times.get("start") or "") if isinstance(training_times, dict) else ""
            result.append((str(started), metadata_path.parent))
    return [path for _, path in sorted(result, key=lambda item: item[0])]


root = Path(__file__).resolve().parent
selection_path = root / "registry_selection.json"
tested_run_path = root / "tested_run.json"
for generated_path in (selection_path, tested_run_path):
    if generated_path.exists():
        generated_path.unlink()
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
seed_demo_into_workspace(root, force=False, dataset_name="learn_demo")
run_st(root, ["scan"])
runs = successful_run_dirs(root)
if not runs:
    device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
    run_st(root, [
        "train", "--data", "learn_demo", "--model", "yolo11n.pt",
        "--img-size", "64", "--epochs", "1", "--device", device, "-y",
    ])
    runs = successful_run_dirs(root)
if not runs:
    raise RuntimeError("no successful training run with a model checkpoint is available for test")

run_dir = runs[-1]
run_st(root, ["test", "--run", str(run_dir), "--formats", "pt", "-y"])
metrics = list(run_dir.rglob("test_metrics*.csv"))
if not metrics or not any(path.stat().st_size > 0 for path in metrics):
    raise RuntimeError("test completed without non-empty test_metrics CSV")
tested_run = run_dir.relative_to(root).as_posix()
tested_run_path.write_text(json.dumps({"run_id": tested_run}, indent=2) + "\n", encoding="utf-8")
print("TEST_OK")

if PROMOTE_TO_REGISTRY:
    matching_manifests = []
    for manifest_path in (root / "models").glob("*/model_manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        source_run = manifest.get("source_run_relative") or manifest.get("source_run")
        if source_run == tested_run:
            matching_manifests.append(manifest_path)
    if not matching_manifests:
        run_st(root, ["registry", "models-add", str(run_dir)])
        for manifest_path in (root / "models").glob("*/model_manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            source_run = manifest.get("source_run_relative") or manifest.get("source_run")
            if source_run == tested_run:
                matching_manifests.append(manifest_path)
    if not matching_manifests:
        raise RuntimeError(f"registry did not create a manifest for run {tested_run}")
    selection_path.write_text(json.dumps({
        "run_id": tested_run,
        "model_manifest": sorted(matching_manifests, key=lambda path: path.stat().st_mtime)[-1].relative_to(root).as_posix(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("REGISTRY_PROMOTION_OK")
