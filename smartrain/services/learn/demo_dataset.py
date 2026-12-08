"""Synthetic tiny YOLO dataset for the learn course."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw


IMAGE_SIZE = 128
HELMET_COLOR = (242, 196, 36)
VEST_COLOR = (245, 128, 32)
STRIPE_COLOR = (225, 232, 236)
SHIRT_COLORS = [(70, 110, 170), (95, 95, 105), (120, 80, 140)]
SKIN_COLORS = [(232, 190, 150), (198, 140, 100), (150, 100, 70)]
BACKGROUNDS = [((176, 206, 230), (150, 140, 120)), ((210, 220, 228), (120, 125, 120)),
               ((160, 190, 210), (170, 150, 110)), ((200, 200, 205), (110, 110, 100))]


def _norm_box(x1: float, y1: float, x2: float, y2: float, size: int = IMAGE_SIZE) -> str:
    """YOLO label values for a pixel box: x_center y_center width height in 0..1."""
    return " ".join(f"{value:.6f}" for value in ((x1 + x2) / 2 / size, (y1 + y2) / 2 / size,
                                                 (x2 - x1) / size, (y2 - y1) / size))


def _draw_worker(draw: ImageDraw.ImageDraw, cx: float, top: float, scale: float, *, helmet: bool, vest: bool,
                 skin: tuple[int, int, int], shirt: tuple[int, int, int]) -> list[tuple[int, tuple[float, ...]]]:
    """Draw a stylised worker; return [(class_index, pixel_box)] for visible helmet (0) and vest (1)."""
    s = scale
    head_r = 7 * s
    head_cy = top + 10 * s
    boxes: list[tuple[int, tuple[float, ...]]] = []
    torso = (cx - 13 * s, head_cy + head_r + 2 * s, cx + 13 * s, head_cy + head_r + 32 * s)
    # Legs and arms first, so the torso and vest cover their joints.
    draw.rectangle((cx - 10 * s, torso[3], cx - 3 * s, torso[3] + 20 * s), fill=(55, 65, 85))
    draw.rectangle((cx + 3 * s, torso[3], cx + 10 * s, torso[3] + 20 * s), fill=(55, 65, 85))
    draw.rectangle((torso[0] - 5 * s, torso[1] + 2 * s, torso[0], torso[1] + 24 * s), fill=shirt)
    draw.rectangle((torso[2], torso[1] + 2 * s, torso[2] + 5 * s, torso[1] + 24 * s), fill=shirt)
    draw.rectangle(torso, fill=shirt)
    if vest:
        draw.rectangle(torso, fill=VEST_COLOR)
        for y in (torso[1] + 10 * s, torso[1] + 20 * s):
            draw.rectangle((torso[0], y, torso[2], y + 3 * s), fill=STRIPE_COLOR)
        boxes.append((1, torso))
    draw.ellipse((cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r), fill=skin)
    if helmet:
        dome = (cx - 10 * s, head_cy - 13 * s, cx + 10 * s, head_cy + 3 * s)
        draw.chord(dome, 180, 360, fill=HELMET_COLOR)
        draw.rectangle((cx - 11 * s, head_cy - 6 * s, cx + 11 * s, head_cy - 4 * s), fill=HELMET_COLOR)
        boxes.append((0, (cx - 11 * s, head_cy - 13 * s, cx + 11 * s, head_cy - 4 * s)))
    else:
        draw.chord((cx - head_r, head_cy - head_r, cx + head_r, head_cy + 1), 180, 360, fill=(60, 40, 30))
    return boxes


def render_scene(index: int, n_classes: int = 2) -> tuple[Image.Image, list[tuple[int, tuple[float, ...]]]]:
    """Render synthetic site photo #index: 1–2 workers. Returns the image and pixel boxes per class."""
    sky, ground = BACKGROUNDS[index % len(BACKGROUNDS)]
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=sky)
    draw = ImageDraw.Draw(img)
    horizon = 78 + (index % 3) * 4
    draw.rectangle((0, horizon, IMAGE_SIZE, IMAGE_SIZE), fill=ground)
    # Scaffolding poles give the scene some structure without adding labelled objects.
    for x in (8 + index * 7 % 20, 110 - index * 5 % 18):
        draw.rectangle((x, 20, x + 3, horizon), fill=(120, 120, 128))
    draw.rectangle((0, 34 + index % 4 * 3, IMAGE_SIZE, 37 + index % 4 * 3), fill=(120, 120, 128))
    variants = [(True, True), (True, False), (False, True), (True, True)]
    layouts = [[(46, 0.95)], [(36, 0.85), (90, 0.8)], [(70, 1.05)], [(34, 0.8), (88, 0.9)]]
    boxes: list[tuple[int, tuple[float, ...]]] = []
    for offset, (cx, scale) in enumerate(layouts[index % len(layouts)]):
        helmet, vest = variants[(index + offset) % len(variants)]
        top = horizon - 62 * scale
        for class_index, box in _draw_worker(
            draw, cx, top, scale, helmet=helmet, vest=vest,
            skin=SKIN_COLORS[(index + offset) % len(SKIN_COLORS)],
            shirt=SHIRT_COLORS[(index + 2 * offset) % len(SHIRT_COLORS)],
        ):
            if class_index < n_classes:
                boxes.append((class_index, box))
    return img, boxes


def _write_scene(images: Path, labels: Path, stem: str, index: int, n_classes: int) -> None:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    img, boxes = render_scene(index, n_classes)
    img.save(images / f"{stem}.jpg", quality=92)
    rows = [f"{class_index} {_norm_box(*box)}" for class_index, box in boxes]
    (labels / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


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
    for split_index, split in enumerate(("train", "val", "test")):
        images = ds / split / "images"
        labels = ds / split / "labels"
        for i in range(per_split):
            _write_scene(images, labels, f"{split}_{i}", i + split_index * per_split, len(names))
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
