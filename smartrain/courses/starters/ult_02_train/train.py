import argparse
from pathlib import Path

from smartrain.core.training.managed_model_resolver import resolve_managed_model
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.services.learn.execution_profile import configure_learn_execution

# Урок подготавливает данные и модель заранее; здесь запускается короткое обучение.

def main() -> None:
    parser = argparse.ArgumentParser()
    # learn-edit:imgsz ИЗМЕНИТЬ: попробуйте другой размер изображения в задании на перенос.
    parser.add_argument("--imgsz", type=int, default=64)
    args = parser.parse_args()
    # Профиль выбирает объём данных, число эпох и доступное устройство.
    execution = configure_learn_execution()
    print(f"TRAIN_IMGSZ={args.imgsz}")
    root = Path(__file__).resolve().parent
    # Подготовка копирует демонстрационные изображения в папку проекта один раз.
    ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
    device = execution["device"]
    print(f"LEARN_PROFILE={execution['id']} train_images={execution['train_images']} epochs={execution['epochs']} device={device}")
    from ultralytics import YOLO
    # YOLO загружает стартовую модель, затем train запускает короткое обучение.
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
    model.train(
        # Размер изображения задаётся параметром выше; остальные условия закреплены.
        data=str(ds / "data.yaml"),
        epochs=execution["epochs"],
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
