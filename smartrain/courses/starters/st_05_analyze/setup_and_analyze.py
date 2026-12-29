"""Prepare two comparable training runs and export their analysis table."""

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

IMAGE_SIZES = (64, 96)
# Два размера входа сравниваем с одинаковым числом кадров в батче.
CPU_BATCH = 4


def run_st(root: Path, argv: list[str]) -> None:
    # Каждая команда работает в workspace урока и наследует выбранный профиль исполнения.
    os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
    os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
    cmd = [sys.executable, "-m", "smartrain", *argv]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, env=os.environ.copy(), check=True)


def successful_runs_by_imgsz(root: Path, dataset_hash: str, expected_epochs: int, device: str,
                             dataset_id: str, previous_runs: set[Path] | None = None) -> dict[int, Path]:
    """Find successful learn_demo runs with real weights and recorded parameters."""
    # Принимаем только подходящие успешные запуски с тем же датасетом и настройками.
    found: dict[int, list[tuple[str, Path]]] = {size: [] for size in IMAGE_SIZES}
    for metadata_path in (root / "runs").rglob("training_metadata.json"):
        # Пропускаем незавершённые или повреждённые записи, не прерывая поиск остальных run.
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, dict):
            continue
        # Сначала связываем run с успешным train и нужным хешем датасета.
        status = metadata.get("status") or {}
        training = status.get("training") if isinstance(status, dict) else {}
        training_info = metadata.get("training_info") or {}
        dataset = training_info.get("dataset") if isinstance(training_info, dict) else {}
        hyperparameters = training_info.get("hyperparameters") if isinstance(training_info, dict) else {}
        if (not isinstance(training, dict) or training.get("success") is not True
                or not isinstance(dataset, dict) or dataset.get("name") != "learn_demo"
                or dataset.get("hash") != dataset_hash
                or not isinstance(hyperparameters, dict)):
            continue
        try:
            size = int(hyperparameters["image_size"])
        except (KeyError, TypeError, ValueError):
            continue
        if size not in found or not any(metadata_path.parent.rglob("*.pt")):
            continue
        # Metadata и args.yaml должны подтверждать одни и те же размер, эпохи и устройство.
        args_paths = [
            path for path in metadata_path.parent.rglob("args.yaml")
            if "tests" not in path.relative_to(metadata_path.parent).parts
        ]
        if not args_paths:
            continue
        try:
            args_data = yaml.safe_load(args_paths[0].read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(args_data, dict):
            continue
        summary = training_info.get("ultralytics_train") or {}
        try:
            args_epochs = int(args_data.get("epochs") or 0)
            summary_epochs = int(summary.get("epochs") or 0) if isinstance(summary, dict) else 0
        except (TypeError, ValueError):
            continue
        if (args_data.get("imgsz") != size or args_epochs != expected_epochs
                or (device == "cpu" and args_data.get("batch") != CPU_BATCH)
                or str(args_data.get("device") if args_data.get("device") is not None else "").casefold() != device.casefold()
                or not isinstance(summary, dict) or summary.get("imgsz") != size
                or summary_epochs != expected_epochs):
            continue
        if not matches_run(metadata_path.parent, dataset_id):
            if previous_runs is None or metadata_path.parent in previous_runs:
                continue
            remember_run(metadata_path.parent, dataset_id)
        # При нескольких повторах выбираем самый поздний подходящий запуск.
        started = ((metadata.get("timestamps") or {}).get("training") or {}).get("start") or ""
        found[size].append((str(started), metadata_path.parent))
    return {size: sorted(runs, key=lambda item: item[0])[-1][1]
            for size, runs in found.items() if runs}


root = Path(__file__).resolve().parent
# Для анализа нужны два сравнимых run: меняется только размер изображения.
execution = configure_learn_execution(training=True)
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
deploy_workspace(str(root))
dataset_id = prepare_dataset(seed_demo_into_workspace(root, force=False, dataset_name="learn_demo"))
run_st(root, ["scan"])
dataset_hash = calculate_dataset_hash(root / "datasets" / "learn_demo")

# Keep the dataset fixed and vary only imgsz. Existing runs are declared inputs;
# on the first pass, create whichever comparison run is still missing.
device = execution["device"]
expected_epochs = int(execution["epochs"])
runs_by_imgsz = successful_runs_by_imgsz(root, dataset_hash, expected_epochs, device, dataset_id)
if (root / "inputs/replay_runs.json").is_file():
    from smartrain.services.learn.replay_inputs import require_selected_runs

    require_selected_runs(root, runs_by_imgsz)
# Повторно используем валидные запуски; недостающие варианты реально обучаем через CLI.
for image_size in IMAGE_SIZES:
    if image_size in runs_by_imgsz and os.environ.get("SMART_TRAIN_FORCE_RETRAIN") != "1":
        print(f"LEARN_REUSE_RUN={runs_by_imgsz[image_size].name} imgsz={image_size}", flush=True)
        continue
    if os.environ.get("SMART_TRAIN_LEARN_CHECK") == "1":
        raise ValueError("analysis_runs_incompatible — повторно нажмите «Запустить» для подготовки пары 64/96")
    previous = {p.parent for p in (root / "runs").rglob("training_metadata.json")}
    print(f"ANALYZE_PREPARE_RUN=imgsz_{image_size} profile={execution['id']} train_images={execution['train_images']} device={device} epochs={expected_epochs}", flush=True)
    run_st(root, [
        "train", "--data", "learn_demo", "--model", starting_weights(execution),
        *(["--batch", str(CPU_BATCH)] if device == "cpu" else []),
        "--img-size", str(image_size), "--epochs", str(expected_epochs), "--device", device, "-y",
    ])
    runs_by_imgsz = successful_runs_by_imgsz(root, dataset_hash, expected_epochs, device, dataset_id, previous)

missing = [size for size in IMAGE_SIZES if size not in runs_by_imgsz]
if missing:
    raise RuntimeError(f"Не найдены успешные run с размером входа: {missing}")
report = root / "analytics" / "runs_summary.csv"
# Таблица формируется штатной командой analyze из metadata и результатов обучения.
report.parent.mkdir(parents=True, exist_ok=True)
run_st(root, ["analyze", "export-table", "-o", str(report)])
if not report.is_file() or report.stat().st_size == 0:
    raise RuntimeError("analyze export-table did not create analytics/runs_summary.csv")

comparison = {
    f"imgsz_{size}": run_dir.relative_to(root).as_posix()
    for size, run_dir in sorted(runs_by_imgsz.items())
}
(report.parent / "comparison_runs.json").write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("ANALYZE_COMPARISON_OK")

# В таблице оставляем только текущую пару и проверяем источник выбранного значения.
import csv

from solution import select_run

with report.open(encoding="utf-8-sig", newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["run_name"] in {p.name for p in runs_by_imgsz.values()}]
metric = "train_best_metrics/mAP50-95(B)"  # learn-edit:metric ИЗМЕНИТЬ — источник для нового варианта
winner = select_run(rows, metric, dataset_hash)
if winner not in {r["run_name"] for r in rows}:
    raise ValueError("select_run должна вернуть run_name одного из двух подходящих запусков")
row = next(r for r in rows if r["run_name"] == winner)
answer = dict(selected_run="runs/learn_demo/" + winner, imgsz=int(row["train_image_size"]),
              metric_value=float(row[metric]), metric_name=metric, metric_source="analytics/runs_summary.csv:" + metric)
(root / "analysis_answer.json").write_text(json.dumps(answer, indent=2), encoding="utf-8")
print(answer)
