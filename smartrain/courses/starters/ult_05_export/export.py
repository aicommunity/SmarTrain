"""Export a static ONNX model and compare raw outputs on held-out frames."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from smartrain.core.training.managed_model_resolver import resolve_managed_model
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution

from smartrain.services.learn.lesson_inputs import selected_checkpoint

parser = argparse.ArgumentParser()
# learn-edit:imgsz ИЗМЕНИТЬ: задайте размер входного изображения для экспортируемой модели.
parser.add_argument("--imgsz", type=int, default=64)
args = parser.parse_args()
execution = configure_learn_execution()
# Экспортируем только после подготовки тех же данных и checkpoint, что в других упражнениях.
root = Path(__file__).resolve().parent
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
weights = root / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
except ModuleNotFoundError as exc:
    raise RuntimeError("Для экспорта и проверки установите: pip install -e '.[learn-export]'") from exc

from ultralytics import YOLO

# Экспорт сохраняет ONNX рядом с весами, поэтому используем отдельную рабочую копию.
selected = selected_checkpoint(root, weights)
if selected != weights:
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selected, weights)
    print("LEARN_REUSE_CHECKPOINT=inputs/checkpoint.pt", flush=True)

# Чистая проверочная копия при необходимости создаёт собственные веса для экспорта.
if not weights.is_file():
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        data=str(ds / "data.yaml"), epochs=execution["epochs"], imgsz=64, batch=1, device=device,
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
