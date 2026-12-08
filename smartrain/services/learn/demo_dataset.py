"""Synthetic tiny YOLO dataset for the learn course."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


def _write_pair(images: Path, labels: Path, stem: str, color: tuple[int, int, int], box: str) -> None:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, 48, 48), fill=color)
    img.save(images / f"{stem}.jpg")
    (labels / f"{stem}.txt").write_text(box + "\n", encoding="utf-8")


def write_yolo_split_dataset(
    root: Path,
    *,
    name: str = "learn_demo",
    class_names: Iterable[str] | None = None,
    per_split: int = 4,
) -> Path:
    """Create YOLO split layout under root/name with train/val/test."""
    names = list(class_names or ["helmet", "vest"])
    ds = root / name
    colors = [(220, 60, 60), (60, 180, 80), (60, 120, 220), (200, 180, 40)]
    for split in ("train", "val", "test"):
        images = ds / split / "images"
        labels = ds / split / "labels"
        for i in range(per_split):
            cls = i % len(names)
            color = colors[cls % len(colors)]
            box = f"{cls} 0.5 0.5 0.4 0.4"
            _write_pair(images, labels, f"{split}_{i}", color, box)
    yaml_path = ds / "data.yaml"
    # Absolute path avoids Ultralytics resolving splits against the process cwd.
    lines = [
        f"path: {ds.resolve().as_posix()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(names)}",
        "names:",
    ]
    for n in names:
        lines.append(f"  - {n}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ds


def seed_demo_into_workspace(workspace: Path, *, force: bool = False, dataset_name: str = "learn_demo") -> Path:
    """Place demo dataset under workspace/raw_data/<name> for smartrain scan."""
    workspace = Path(workspace).resolve()
    raw = workspace / "raw_data" / dataset_name
    if raw.exists() and not force:
        return raw
    if raw.exists() and force:
        import shutil

        shutil.rmtree(raw)
    return write_yolo_split_dataset(workspace / "raw_data", name=dataset_name)


def _refresh_data_yaml_path(ds: Path) -> None:
    """Rewrite absolute path key so checks work after copy_project/sync_back."""
    import yaml

    yaml_path = ds / "data.yaml"
    if not yaml_path.is_file():
        return
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return
    data["path"] = ds.resolve().as_posix()
    yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def seed_demo_into_project(project: Path, *, force: bool = False, dataset_name: str = "dataset") -> Path:
    """Place demo dataset inside a learn unit project directory."""
    project = Path(project).resolve()
    target = project / dataset_name
    if target.exists() and not force:
        _refresh_data_yaml_path(target)
        return target
    if target.exists() and force:
        import shutil

        shutil.rmtree(target)
    return write_yolo_split_dataset(project, name=dataset_name)
