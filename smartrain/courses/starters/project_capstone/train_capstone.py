"""Запустите короткое обучение для собственного итогового мини-проекта."""

from pathlib import Path

from ultralytics import YOLO

from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution, starting_weights
from smartrain.services.learn.training_cache import train_or_reuse

root = Path(__file__).resolve().parent
# Профиль выбирает доступное устройство и согласованный бюджет короткого запуска.
execution = configure_learn_execution(training=True)
# Учебный датасет создаётся один раз; последующие запуски используют его же.
ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
device = execution["device"]
print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
model = YOLO(starting_weights(execution))
# Обучение пишет параметры и checkpoint в отдельный каталог итогового эксперимента.
train_or_reuse(model.train,
    data=str(ds / "data.yaml"),
    epochs=execution["epochs"],
    imgsz=64,  # learn-edit:imgsz ИЗМЕНИТЬ: выберите размер изображения для своего эксперимента
    batch=execution.get("batch", 1), seed=execution.get("seed", 0),
    device=device,
    project=str(root / "runs" / "detect"),
    name="capstone",
    exist_ok=True,
    verbose=False,
)
print("CAPSTONE_OK")
