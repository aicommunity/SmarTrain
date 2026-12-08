import argparse
import os
from pathlib import Path
# Датасет и модель подготовлены курсом; изменяемый параметр задаётся ниже.
from smartrain.services.learn.demo_dataset import seed_demo_into_project
from smartrain.core.training.managed_model_resolver import resolve_managed_model


def main() -> None:
    parser = argparse.ArgumentParser()
    # ИЗМЕНИТЬ: попробуйте другой размер изображения в задании на перенос.
    parser.add_argument("--imgsz", type=int, default=64)
    args = parser.parse_args()
    print(f"TRAIN_IMGSZ={args.imgsz}")
    root = Path(__file__).resolve().parent
    # Подготовка копирует демонстрационные изображения в папку проекта один раз.
    ds = seed_demo_into_project(root, force=False, dataset_name="dataset")
    device = (os.environ.get("SMART_TRAIN_LEARN_DEVICE") or "cpu").strip() or "cpu"
    print(f"learn.device={device}")
    from ultralytics import YOLO
    # YOLO загружает стартовую модель, затем train запускает короткое обучение.
    model = YOLO(resolve_managed_model("yolo11n.pt") or "yolo11n.pt")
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
