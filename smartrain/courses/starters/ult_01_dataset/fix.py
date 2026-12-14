"""Проверьте YAML-пути и разметку; скрипт только диагностирует конфиг и не чинит его сам."""

from __future__ import annotations

from pathlib import Path

import yaml


def inside(base: Path, configured: str) -> Path:
    # Разрешаем только пути внутри корня датасета и отклоняем выход через ../.
    value = Path(configured)
    path = (base / value).resolve() if not value.is_absolute() else value.resolve()
    path.relative_to(base.resolve())
    return path


def main() -> None:
    # Валидатор читает тот же файл, который открыт в редакторе урока.
    project = Path(__file__).resolve().parent
    yaml_path = project / "dataset" / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Не найден конфиг {yaml_path.relative_to(project)}")
    # YAML читается как данные: не запускаем и не исправляем содержимое за ученика.
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml должен содержать объект YAML")
    # Сначала проверяем корень, затем train/val/test и пары изображение-метка.
    configured_root = config.get("path")
    if not isinstance(configured_root, str) or not configured_root.strip() or configured_root == "REPLACE_ME":
        raise ValueError("Исправьте path: укажите . для каталога dataset")
    root = inside(yaml_path.parent, configured_root)
    if not root.is_dir():
        raise ValueError(f"Каталог датасета не найден: {configured_root}")
    names = config.get("names")
    # Число имён задаёт допустимый диапазон class_id в текстовых метках.
    if not isinstance(names, list) or not names or int(config.get("nc", -1)) != len(names):
        raise ValueError("Поля nc и names должны совпадать по числу классов")
    checked = 0
    if names != ["helmet", "vest"]:
        raise ValueError("Для этого набора порядок names должен быть helmet, vest (ID 0 и 1)")
    for split in ("train", "val", "test"):
        value = config.get(split)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Не указан путь для split {split}")
        images = inside(root, value)
        if not images.is_dir():
            raise ValueError(f"Папка изображений {split} не найдена: {value}")
        labels = images.parent / "labels"
        if not labels.is_dir():
            raise ValueError(f"Папка labels для {split} не найдена")
        image_files = [*images.glob("*.jpg"), *images.glob("*.jpeg"), *images.glob("*.png")]
        # У каждой картинки должна быть одноимённая YOLO-разметка с известным class_id.
        for image in image_files:
            label = labels / f"{image.stem}.txt"
            if not label.is_file():
                raise ValueError(f"Нет метки для изображения {image.name}")
            for row in label.read_text(encoding="utf-8").splitlines():
                values = row.split()
                if len(values) != 5:
                    raise ValueError(f"Некорректная строка метки в {label.name}")
                class_id = int(values[0])
                if not 0 <= class_id < len(names):
                    raise ValueError(f"Индекс класса {class_id} отсутствует в names")
            checked += 1
        if not image_files:
            raise ValueError(f"В split {split} нет изображений")
    print(f"DATASET_OK: проверено изображений {checked}")


if __name__ == "__main__":
    main()
