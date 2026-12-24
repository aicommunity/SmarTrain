"""Создайте намеренно несбалансированный учебный набор и обработайте train."""

import os
import random
import subprocess
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from smartrain.core.runtime.workspace_paths import deploy_workspace

# Ученик меняет стратегию только для train; проверочные выборки должны остаться прежними.
STRATEGY = "copy"  # learn-edit:strategy ИЗМЕНИТЬ: для переноса задайте "oversample".
DATASET_NAME = "prep_source"
OUTPUT_NAME = "prep_demo"
# Каска вместе с козырьком занимает (41, 31)–(87, 50), жилет — (39, 34)–(89, 98).
BOXES = ("0.5 0.31640625 0.359375 0.1484375", "0.5 0.515625 0.390625 0.5")


def _draw_sample(path: Path, class_id: int, index: int, *, split: str) -> None:
    # Seed даёт повторяемые картинки: один и тот же пример всегда получает тот же фон.
    split_offset = {"train": 0, "val": 10_000, "test": 20_000}[split]
    rng = random.Random(23_000 + index + class_id * 100 + split_offset)
    background = (rng.randrange(175, 235), rng.randrange(180, 230), rng.randrange(185, 240))
    image = Image.new("RGB", (128, 128), background)
    draw = ImageDraw.Draw(image)
    if class_id == 0:
        # Упрощённое изображение каски; рамка соответствует классу 0 (helmet).
        x1, y1, x2, y2 = 43, 31, 85, 61
        draw.pieslice((x1, y1, x2, y2), 180, 360, fill=(242, 196, 36), outline=(110, 82, 12))
        draw.rectangle((x1 - 2, 45, x2 + 2, 50), fill=(242, 196, 36), outline=(110, 82, 12))
    else:
        # Упрощённое изображение жилета; рамка соответствует классу 1 (vest).
        x1, y1, x2, y2 = 39, 34, 89, 98
        draw.polygon(
            [(x1 + 8, y1), (x1 + 18, y1 + 4), (x2 - 18, y1 + 4), (x2 - 8, y1),
             (x2, y1 + 13), (x2 - 7, y1 + 20), (x2 - 7, y2), (x1 + 7, y2),
             (x1 + 7, y1 + 20), (x1, y1 + 13)],
            fill=(245, 128, 32), outline=(115, 57, 14),
        )
        draw.rectangle((x1 + 8, y1 + 30, x2 - 8, y1 + 36), fill=(235, 238, 230))
    image.save(path, format="JPEG", quality=92)


def prepare_source(root: Path) -> Path:
    # Синтетический исходник специально перекошен, чтобы oversample было на чём показать.
    source = root / "raw_data" / DATASET_NAME
    if (source / "data.yaml").is_file():
        return source
    for split in ("train", "val", "test"):
        (source / split / "images").mkdir(parents=True, exist_ok=True)
        (source / split / "labels").mkdir(parents=True, exist_ok=True)

    # Перекос train: 18 кадров helmet и 2 кадра vest. Эффект STRATEGY виден сразу.
    train_specs = [(0, index) for index in range(18)] + [(1, index) for index in range(2)]
    for index, (class_id, variation) in enumerate(train_specs):
        stem = f"train_{index:02d}"
        _draw_sample(source / "train" / "images" / f"{stem}.jpg", class_id, variation, split="train")
        box = BOXES[class_id]
        (source / "train" / "labels" / f"{stem}.txt").write_text(
            f"{class_id} {box}\n", encoding="utf-8"
        )

    # Фиксированные val/test: обе стратегии должны оставить их без изменений.
    for split in ("val", "test"):
        for class_id in (0, 1):
            stem = f"{split}_{class_id}"
            _draw_sample(source / split / "images" / f"{stem}.jpg", class_id, class_id, split=split)
            box = BOXES[class_id]
            (source / split / "labels" / f"{stem}.txt").write_text(
                f"{class_id} {box}\n", encoding="utf-8"
            )

    # data.yaml связывает относительные каталоги изображений с двумя классами.
    data = {
        "path": source.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": ["helmet", "vest"],
    }
    (source / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return source


root = Path(__file__).resolve().parent
# CLI получает workspace через окружение, поэтому команды ниже работают локально.
os.environ["SMART_TRAIN_WORKSPACE"] = str(root)
os.environ["SMART_TRAIN_FORCE_NON_INTERACTIVE"] = "1"
deploy_workspace(str(root))
prepare_source(root)

# Сначала индексируем исходный набор, затем строим новый только из его train-части.
for args in (
    ["scan"],
    [
        "balance", "--dataset", DATASET_NAME, "--strategy", STRATEGY,
        "--output-name", OUTPUT_NAME, "--target", "3.0", "--max-ratio", "8",
        "--max-repeat-per-image", "20", "--emit-balance-report", "--seed", "23",
    ],
):
    command = [sys.executable, "-m", "smartrain", *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=root, env=os.environ.copy(), check=True)

result = root / "datasets" / OUTPUT_NAME / "data.yaml"
# Проверяем итоговый контракт, а не только код возврата команды balance.
if not result.is_file():
    raise RuntimeError(f"balance did not create {result.relative_to(root)}")
print(f"PREP_OK strategy={STRATEGY}")

# Сравниваем кадры с жилетом в исходном и полученном train.
import json

from solution import frame_share

from smartrain.services.learn.practice_data import frame_labels

shares = {name: frame_share(frame_labels(root / dataset), 1)
          for name, dataset in [("before", "raw_data/prep_source"), ("after", "datasets/prep_demo")]}
(root / "shares.json").write_text(json.dumps(shares, indent=2), encoding="utf-8")
print(shares)
