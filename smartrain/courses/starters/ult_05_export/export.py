"""Export a static ONNX model and compare raw outputs on held-out frames."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights
from smartrain.services.learn.lesson_inputs import selected_checkpoint
from smartrain.services.learn.training_cache import train_or_reuse

parser = argparse.ArgumentParser()
# learn-edit:imgsz ИЗМЕНИТЬ: задайте размер входного изображения для экспортируемой модели.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution(training=True)
# Экспортируем только после подготовки тех же данных и checkpoint, что в других упражнениях.
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
from smartrain.services.learn.export_dependencies import require_export

require_export()

from ultralytics import YOLO

# Экспорт сохраняет ONNX рядом с весами, поэтому используем отдельную рабочую копию.
selected = selected_checkpoint(root, weights)
if selected != weights:
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selected, weights)
    print("LEARN_REUSE_CHECKPOINT=inputs/checkpoint.pt", flush=True)

# Чистая проверочная копия при необходимости создаёт собственные веса для экспорта.
if selected == weights:
    model = YOLO(starting_weights(execution))
    train_or_reuse(model.train,
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=execution.get("batch", 1), seed=execution.get("seed", 0), device=device,
        project=str(root / "runs" / "detect"), name="learn_train", exist_ok=True, verbose=False,
    )
if not weights.is_file():
    raise RuntimeError("Обучение не создало runs/detect/learn_train/weights/best.pt")

# Фиксированный статический FP32 экспорт упрощает сравнение сырых выходов моделей.
model = YOLO(str(weights))
exported = model.export(
    format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False,
    nms=False, half=False, device="cpu",
)
onnx_path = Path(exported) if exported else weights.with_suffix(".onnx")
if not onnx_path.is_file():
    raise FileNotFoundError(f"Ultralytics не создал ONNX: {onnx_path}")

# Отдельный worker проверяет структуру ONNX и численную близость до NMS.
report_path = root / "runs" / "detect" / "learn_export" / "parity_report.json"
command = [
    sys.executable, "-m", "smartrain.services.learn.export_parity_worker",
    "--weights", str(weights), "--onnx", str(onnx_path),
    "--images", str(ds / "test" / "images"), "--imgsz", str(args.imgsz),
    "--report", str(report_path), "--rtol", "1e-3", "--atol", "1e-4",
]
subprocess.run(command, cwd=root, check=True)
print(f"EXPORT_ONNX={onnx_path.relative_to(root).as_posix()}")
print(f"EXPORT_PARITY_REPORT={report_path.relative_to(root).as_posix()}")
print("EXPORT_OK")
