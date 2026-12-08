"""Versioned synthetic YOLO dataset for the SmarTrain Learn course."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from smartrain.services.learn.execution_profile import execution_profile

IMAGE_SIZE = 128
GENERATOR_VERSION = 2
DEFAULT_SEED = 20261209
HELMET_COLOR = (242, 196, 36)
VEST_COLOR = (245, 128, 32)
STRIPE_COLOR = (235, 238, 230)
SHIRT_COLORS = [(55, 102, 158), (93, 92, 102), (119, 74, 132), (52, 126, 116), (157, 83, 55)]
SKIN_COLORS = [(232, 190, 150), (198, 140, 100), (150, 100, 70), (218, 164, 120)]
BACKGROUNDS = [
    ((176, 206, 230), (150, 140, 120)),
    ((210, 220, 228), (120, 125, 120)),
    ((160, 190, 210), (170, 150, 110)),
    ((200, 200, 205), (110, 110, 100)),
    ((188, 213, 203), (142, 131, 109)),
    ((223, 201, 178), (123, 123, 116)),
]
CLASS_NAMES = ("helmet", "vest")


def _scene_rng(seed: int, split: str, index: int) -> random.Random:
    payload = f"{GENERATOR_VERSION}:{seed}:{split}:{index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _norm_box(x1: float, y1: float, x2: float, y2: float, size: int = IMAGE_SIZE) -> str:
    """YOLO label values for a pixel box: x_center y_center width height in 0..1."""
    x1, x2 = max(0.0, x1), min(float(size), x2)
    y1, y2 = max(0.0, y1), min(float(size), y2)
    return " ".join(
        f"{value:.6f}"
        for value in ((x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size)
    )


def _draw_worker(
    draw: ImageDraw.ImageDraw,
    cx: float,
    top: float,
    scale: float,
    *,
    helmet: bool,
    vest: bool,
    skin: tuple[int, int, int],
    shirt: tuple[int, int, int],
) -> list[tuple[str, tuple[float, ...]]]:
    """Draw one worker and return boxes named by class, before class-ID mapping."""
    s = scale
    head_r = 7 * s
    head_cy = top + 10 * s
    boxes: list[tuple[str, tuple[float, ...]]] = []
    torso = (cx - 13 * s, head_cy + head_r + 2 * s, cx + 13 * s, head_cy + head_r + 32 * s)
    draw.rectangle((cx - 10 * s, torso[3], cx - 3 * s, torso[3] + 20 * s), fill=(55, 65, 85))
    draw.rectangle((cx + 3 * s, torso[3], cx + 10 * s, torso[3] + 20 * s), fill=(55, 65, 85))
    draw.rectangle((torso[0] - 5 * s, torso[1] + 2 * s, torso[0], torso[1] + 24 * s), fill=shirt)
    draw.rectangle((torso[2], torso[1] + 2 * s, torso[2] + 5 * s, torso[1] + 24 * s), fill=shirt)
    draw.rectangle(torso, fill=VEST_COLOR if vest else shirt)
    if vest:
        for y in (torso[1] + 10 * s, torso[1] + 20 * s):
            draw.rectangle((torso[0], y, torso[2], y + 3 * s), fill=STRIPE_COLOR)
        boxes.append(("vest", torso))
    draw.ellipse((cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r), fill=skin)
    if helmet:
        dome = (cx - 10 * s, head_cy - 13 * s, cx + 10 * s, head_cy + 3 * s)
        draw.pieslice(dome, 180, 360, fill=HELMET_COLOR)
        draw.rectangle((cx - 11 * s, head_cy - 6 * s, cx + 11 * s, head_cy - 4 * s), fill=HELMET_COLOR)
        boxes.append(("helmet", (cx - 11 * s, head_cy - 13 * s, cx + 11 * s, head_cy - 4 * s)))
    else:
        draw.chord((cx - head_r, head_cy - head_r, cx + head_r, head_cy + 1), 180, 360, fill=(60, 40, 30))
    return boxes


def render_scene(
    index: int,
    n_classes: int = 2,
    *,
    seed: int = DEFAULT_SEED,
    split: str = "train",
    class_names: Iterable[str] | None = None,
) -> tuple[Image.Image, list[tuple[int, tuple[float, ...]]]]:
    """Render a deterministic varied scene and its class-indexed pixel boxes."""
    names = list(class_names) if class_names is not None else list(CLASS_NAMES[:n_classes])
    if not names or any(name not in CLASS_NAMES for name in names) or len(set(names)) != len(names):
        raise ValueError(f"class_names must be a non-empty subset of {CLASS_NAMES!r}")
    class_ids = {name: idx for idx, name in enumerate(names)}
    rng = _scene_rng(seed, split, index)

    sky, ground = rng.choice(BACKGROUNDS)
    light = rng.choice((-12, -6, 0, 5, 10))

    def tone(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(max(0, min(255, channel + light)) for channel in color)

    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=tone(sky))
    draw = ImageDraw.Draw(img)
    horizon = rng.randint(72, 90)
    draw.rectangle((0, horizon, IMAGE_SIZE, IMAGE_SIZE), fill=tone(ground))

    # Background details vary independently from object layout and remain unlabeled.
    for _ in range(rng.randint(1, 3)):
        cloud_x = rng.randint(4, 94)
        cloud_y = rng.randint(7, max(9, horizon - 48))
        cloud_w = rng.randint(14, 30)
        cloud_color = tone((225, 229, 228))
        draw.ellipse((cloud_x, cloud_y, cloud_x + cloud_w, cloud_y + 7), fill=cloud_color)
    scaffold_y = rng.randint(24, 42)
    draw.rectangle((0, scaffold_y, IMAGE_SIZE, scaffold_y + rng.randint(2, 5)), fill=tone((115, 119, 123)))
    pole_xs = rng.sample(range(5, 119), 2)
    for x in pole_xs:
        draw.rectangle((x, rng.randint(15, 24), x + rng.randint(2, 4), horizon), fill=tone((116, 117, 121)))
    for _ in range(rng.randint(1, 4)):
        x = rng.randint(0, 118)
        y = rng.randint(horizon + 4, 124)
        draw.rectangle((x, y, min(127, x + rng.randint(3, 10)), min(127, y + rng.randint(1, 3))),
                       fill=tone(rng.choice(((95, 116, 95), (135, 117, 92), (104, 109, 111)))))

    worker_count = rng.choice((1, 1, 2))
    centers = rng.sample((25, 40, 55, 73, 88, 103), worker_count)
    boxes: list[tuple[int, tuple[float, ...]]] = []
    for worker_index, cx in enumerate(sorted(centers)):
        scale = rng.choice((0.66, 0.76, 0.88, 0.98, 1.05))
        top = horizon - 62 * scale + rng.randint(-3, 3)
        helmet = rng.random() < 0.72
        vest = rng.random() < 0.68
        if "helmet" not in class_ids:
            helmet = False
        if "vest" not in class_ids:
            vest = False
        worker_boxes = _draw_worker(
            draw,
            cx + rng.uniform(-2.0, 2.0),
            top,
            scale,
            helmet=helmet,
            vest=vest,
            skin=rng.choice(SKIN_COLORS),
            shirt=rng.choice(SHIRT_COLORS),
        )
        for class_name, box in worker_boxes:
            if class_name in class_ids:
                boxes.append((class_ids[class_name], box))
    return img, boxes


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_scene(
    images: Path,
    labels: Path,
    stem: str,
    index: int,
    *,
    split: str,
    seed: int,
    class_names: list[str],
) -> tuple[Path, Path, list[int]]:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    image_path = images / f"{stem}.jpg"
    label_path = labels / f"{stem}.txt"
    img, boxes = render_scene(index, seed=seed, split=split, class_names=class_names)
    img.save(image_path, quality=94, optimize=False)
    rows = [f"{class_index} {_norm_box(*box)}" for class_index, box in boxes]
    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return image_path, label_path, [class_index for class_index, _ in boxes]


def _profile_counts(profile: str | None, per_split: int | None) -> tuple[str, dict[str, int]]:
    if per_split is not None:
        value = int(per_split)
        if value < 1:
            raise ValueError("per_split must be at least one")
        return "custom", {split: value for split in ("train", "val", "test")}
    # An explicit profile is also useful for preparing offline fixtures. When no
    # profile is named, the active Learn/device selection must be available.
    resolved = execution_profile(profile=profile, validate_device=profile is None)
    return str(resolved["dataset_profile"]), {
        "train": int(resolved["train_images"]),
        "val": int(resolved["val_images"]),
        "test": int(resolved["test_images"]),
    }


def write_yolo_split_dataset(
    root: Path,
    *,
    name: str = "learn_demo",
    class_names: Iterable[str] | None = None,
    per_split: int | None = None,
    profile: str | None = None,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Create a deterministic, manifest-backed split dataset under ``root/name``."""
    names = list(class_names or CLASS_NAMES)
    if not names or any(class_name not in CLASS_NAMES for class_name in names) or len(set(names)) != len(names):
        raise ValueError(f"class_names must be a non-empty subset of {CLASS_NAMES!r}")
    profile_name, counts = _profile_counts(profile, per_split)
    ds = Path(root) / name
    file_records: list[dict[str, str]] = []
    class_counts: dict[str, dict[str, int]] = {}
    image_hashes_by_split: dict[str, set[str]] = {}

    for split in ("train", "val", "test"):
        images = ds / split / "images"
        labels = ds / split / "labels"
        class_counts[split] = {class_name: 0 for class_name in names}
        image_hashes_by_split[split] = set()
        for index in range(counts[split]):
            stem = f"{split}_{index}"
            image_path, label_path, class_ids = _write_scene(
                images,
                labels,
                stem,
                index,
                split=split,
                seed=seed,
                class_names=names,
            )
            image_hash = _sha256_file(image_path)
            image_hashes_by_split[split].add(image_hash)
            file_records.append(
                {
                    "scene_id": f"{split}-{index:04d}",
                    "image": image_path.relative_to(ds).as_posix(),
                    "image_sha256": image_hash,
                    "label": label_path.relative_to(ds).as_posix(),
                    "label_sha256": _sha256_file(label_path),
                }
            )
            for class_id in class_ids:
                class_counts[split][names[class_id]] += 1

    seen: set[str] = set()
    for split in ("train", "val", "test"):
        duplicates = seen.intersection(image_hashes_by_split[split])
        if duplicates:
            raise RuntimeError(f"Дубликаты изображений между split обнаружены в {split}: {len(duplicates)}")
        seen.update(image_hashes_by_split[split])

    yaml_path = ds / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {ds.resolve().as_posix()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(names)}",
        "names:",
    ]
    lines.extend(f"  - {class_name}" for class_name in names)
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "generator": "smartrain.synthetic_safety_dataset",
        "generator_version": GENERATOR_VERSION,
        "seed": int(seed),
        "profile": profile_name,
        "image_size": IMAGE_SIZE,
        "class_names": names,
        "split_counts": counts,
        "class_counts": class_counts,
        "splits": {
            split: [f"{split}-{index:04d}" for index in range(counts[split])]
            for split in ("train", "val", "test")
        },
        "files": file_records,
    }
    (ds / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return ds


def seed_demo_into_workspace(
    workspace: Path,
    *,
    force: bool = False,
    dataset_name: str = "learn_demo",
    profile: str | None = None,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Place the selected profile under workspace/raw_data/<dataset_name>."""
    workspace = Path(workspace).resolve()
    raw = workspace / "raw_data" / dataset_name
    if raw.exists() and not force:
        return raw
    if raw.exists() and force:
        import shutil

        shutil.rmtree(raw)
    return write_yolo_split_dataset(workspace / "raw_data", name=dataset_name, profile=profile, seed=seed)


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


def seed_demo_into_project(
    project: Path,
    *,
    force: bool = False,
    dataset_name: str = "dataset",
    profile: str | None = None,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Place the selected demo profile inside a lesson project directory."""
    project = Path(project).resolve()
    target = project / dataset_name
    if target.exists() and not force:
        _refresh_data_yaml_path(target)
        return target
    if target.exists() and force:
        import shutil

        shutil.rmtree(target)
    return write_yolo_split_dataset(project, name=dataset_name, profile=profile, seed=seed)
