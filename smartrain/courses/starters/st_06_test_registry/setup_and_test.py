"""Найдите успешный запуск, выполните тест модели и проверьте его метрики."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from smartrain.core.runtime.workspace_paths import deploy_workspace
from smartrain.services.datasets.dataset_hash import calculate_dataset_hash
from smartrain.services.learn.demo_dataset import seed_demo_into_workspace
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights
from smartrain.services.learn.training_inputs import matches_run, prepare_dataset, remember_run

# learn-edit:promotion ИЗМЕНИТЬ: после практики включите продвижение проверенного run в models/.
PROMOTE_TO_REGISTRY = False


def run_st(root: Path, argv: list[str]) -> None:
    # Используем команды продукта, чтобы тестирование и registry имели обычную семантику.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_run_dirs(root: Path, dataset_hash: str, expected_epochs: int, device: str) -> list[Path]:
    # Подбираем только успешные веса для текущего набора и профиля исполнения.
    result = []
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        # Повреждённые или незавершённые запуски не подходят для тестирования.
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        # Оставляем только checkpoint, обученный на текущем наборе данных.
        status = data.get("status") or {}
        training = status.get("training") if isinstance(status, dict) else {}
        info = data.get("training_info") or {}
        dataset = info.get("dataset") if isinstance(info, dict) else {}
        if (not isinstance(training, dict) or training.get("success") is not True
                or not isinstance(dataset, dict) or dataset.get("hash") != dataset_hash):
            continue
        # Проверяем параметры Ultralytics: run должен соответствовать активному профилю.
        args_paths = [path for path in metadata_path.parent.rglob("args.yaml")
                      if path.is_file() and "tests" not in path.relative_to(metadata_path.parent).parts]
        if not args_paths:
            continue
        try:
            args_data = yaml.safe_load(args_paths[0].read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(args_data, dict):
            continue
        try:
            args_epochs = int(args_data.get("epochs") or 0)
        except (TypeError, ValueError):
            continue
        if (args_data.get("imgsz") != 64 or dataset.get("name") != "learn_demo" or args_epochs != expected_epochs
                or str(args_data.get("device") if args_data.get("device") is not None else "").casefold() != device.casefold()):
            continue
        if any(path.is_file() for path in metadata_path.parent.rglob("*.pt")
               if "tests" not in path.relative_to(metadata_path.parent).parts):
            timestamps = data.get("timestamps")
            training_times = timestamps.get("training") if isinstance(timestamps, dict) else {}
            started = (training_times.get("start") or "") if isinstance(training_times, dict) else ""
            result.append((str(started), metadata_path.parent))
    return [path for _, path in sorted(result, key=lambda item: item[0])]


root = Path(__file__).resolve().parent
# Удаляем только указатели, которые этот скрипт создаёт заново в текущей попытке.
execution = configure_learn_execution(training=True)
selection_path = root / "registry_selection.json"
tested_run_path = root / "tested_run.json"
for generated_path in (selection_path, tested_run_path):
    if generated_path.exists():
        generated_path.unlink()
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
dataset_id = prepare_dataset(seed_demo_into_workspace(root, force=False, dataset_name="learn_demo"))
run_st(root, ["scan"])
device = execution["device"]
dataset_hash = calculate_dataset_hash(root / "datasets" / "learn_demo")
runs = successful_run_dirs(root, dataset_hash, int(execution["epochs"]), device)
previous = {p.parent for p in (root / "runs").rglob("training_metadata.json")}
runs = [run for run in runs if matches_run(run, dataset_id)]
if os.environ.get("SMART_TRAIN_FORCE_RETRAIN") == "1":
    runs = []
if (root / "inputs/replay_runs.json").is_file():
    from smartrain.services.learn.replay_inputs import require_selected_runs

    require_selected_runs(root, {64: runs[-1]} if runs else {})
if runs:
    print("LEARN_REUSE_RUN=" + runs[-1].relative_to(root).as_posix(), flush=True)
if not runs:
    print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}", flush=True)
    run_st(root, [
        "train", "--data", "learn_demo", "--model", starting_weights(execution),
        *(["--batch", "4"] if device == "cpu" else []),
        "--img-size", "64", "--epochs", str(execution["epochs"]), "--device", device, "-y",
    ])
    runs = [p for p in successful_run_dirs(root, dataset_hash, int(execution["epochs"]), device)
            if p not in previous]
    if runs:
        remember_run(runs[-1], dataset_id)
if not runs:
    raise RuntimeError("no successful training run with a model checkpoint is available for test")

run_dir = runs[-1]
# Отдельный test измеряет обобщение на отложенной выборке; это не метрики train/val.
run_st(root, ["test", "--run", str(run_dir), "--formats", "pt", "-y"])
# Успех требует непустой таблицы измерений, а не только нулевого кода выхода CLI.
metrics = list(run_dir.rglob("test_metrics*.csv"))
if not metrics or not any(path.stat().st_size > 0 for path in metrics):
    raise RuntimeError("test completed without non-empty test_metrics CSV")
tested_run = run_dir.relative_to(root).as_posix()
tested_run_path.write_text(json.dumps({"run_id": tested_run}, indent=2) + "\n", encoding="utf-8")
print("TEST_OK")

if PROMOTE_TO_REGISTRY:
    # В реестр добавляем только проверенный запуск, если он ещё не зарегистрирован.
    # Манифест связывает доступную модель с тем run, для которого только что измерен test.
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
