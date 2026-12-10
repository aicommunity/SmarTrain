"""Versioned synthetic YOLO dataset for the SmarTrain Learn course."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from smartrain.services.learn.execution_profile import execution_profile

IMAGE_SIZE = 128
# v3: crowded scenes with overlaps, small far workers, people cut by the frame edge, look-alike
# distractors (yellow buckets, orange cones), uneven light, sensor noise and blur. A model trained on
# it makes errors worth discussing; v2 scenes were solved almost perfectly by the reference model.
GENERATOR_VERSION = 3
DEFAULT_SEED = 20261209
# An object is labeled only when at least this share of its pixels stays visible.
MIN_VISIBLE_FRACTION = 0.25
HELMET_COLOR = (242, 196, 36)
VEST_COLOR = (245, 128, 32)
STRIPE_COLOR = (235, 238, 230)
BUCKET_COLORS = [(236, 188, 44), (226, 202, 60), (240, 176, 30)]
CONE_COLOR = (238, 112, 28)
# The orange shirt and the yellow knitted cap are deliberate look-alikes of a vest and a helmet.
SHIRT_COLORS = [(55, 102, 158), (93, 92, 102), (119, 74, 132), (52, 126, 116), (157, 83, 55), (222, 122, 48)]
CAP_COLOR = (226, 188, 58)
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
_OCCLUDER = 255
_PAD = IMAGE_SIZE  # margin of the canvas used to measure an object's full, unclipped area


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
    paint: Callable[[str], int | tuple[int, ...] | str],
) -> None:
    """Draw one worker; ``paint`` maps a body part to its fill (a colour, or an ID in a mask)."""
    s = scale
    head_r = 7 * s
    head_cy = top + 10 * s
    torso = (cx - 13 * s, head_cy + head_r + 2 * s, cx + 13 * s, head_cy + head_r + 32 * s)
    draw.rectangle((cx - 10 * s, torso[3], cx - 3 * s, torso[3] + 20 * s), fill=paint("legs"))
    draw.rectangle((cx + 3 * s, torso[3], cx + 10 * s, torso[3] + 20 * s), fill=paint("legs"))
    draw.rectangle((torso[0] - 5 * s, torso[1] + 2 * s, torso[0], torso[1] + 24 * s), fill=paint("arms"))
    draw.rectangle((torso[2], torso[1] + 2 * s, torso[2] + 5 * s, torso[1] + 24 * s), fill=paint("arms"))
    draw.rectangle(torso, fill=paint("vest" if vest else "shirt"))
    if vest:
        for y in (torso[1] + 10 * s, torso[1] + 20 * s):
            draw.rectangle((torso[0], y, torso[2], y + 3 * s), fill=paint("stripe"))
    draw.ellipse((cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r), fill=paint("head"))
    if helmet:
        dome = (cx - 10 * s, head_cy - 13 * s, cx + 10 * s, head_cy + 3 * s)
        draw.pieslice(dome, 180, 360, fill=paint("helmet"))
        draw.rectangle((cx - 11 * s, head_cy - 6 * s, cx + 11 * s, head_cy - 4 * s), fill=paint("helmet"))
    else:
        draw.chord((cx - head_r, head_cy - head_r, cx + head_r, head_cy + 1), 180, 360, fill=paint("hair"))
        draw.chord((cx - head_r, head_cy - head_r - 2 * s, cx + head_r, head_cy - 1 * s), 180, 360, fill=paint("cap"))


def _draw_distractor(draw: ImageDraw.ImageDraw, rng: random.Random, horizon: int) -> None:
    """Unlabeled look-alikes: a yellow bucket resembles a helmet; a cone or a striped barrier, a vest."""
    x = rng.uniform(2, IMAGE_SIZE - 14)
    base = rng.uniform(horizon + 3, IMAGE_SIZE - 2)
    size = rng.uniform(6, 13)
    kind = rng.random()
    if kind < 0.3:
        width, height = size * rng.uniform(1.6, 2.6), size * rng.uniform(0.9, 1.4)
        draw.rectangle((x, base - height, x + width, base), fill=VEST_COLOR)
        for y in (base - height * 0.7, base - height * 0.35):
            draw.rectangle((x, y, x + width, y + max(1.0, height * 0.12)), fill=STRIPE_COLOR)
        draw.rectangle((x + 1, base, x + 2, base + 3), fill=(70, 70, 70))
        draw.rectangle((x + width - 2, base, x + width - 1, base + 3), fill=(70, 70, 70))
    elif kind < 0.65:
        color = rng.choice(BUCKET_COLORS)
        draw.rectangle((x, base - size * 0.8, x + size, base), fill=color)
        draw.pieslice((x, base - size * 1.25, x + size, base - size * 0.35), 180, 360, fill=color)
        draw.line((x + 1, base - size * 0.8, x + size / 2, base - size * 1.25, x + size - 1, base - size * 0.8),
                  fill=(90, 90, 90), width=1)
    else:
        draw.polygon([(x, base), (x + size, base), (x + size / 2, base - size * 1.5)], fill=CONE_COLOR)
        draw.rectangle((x + size * 0.25, base - size * 0.75, x + size * 0.75, base - size * 0.55), fill=STRIPE_COLOR)
        draw.rectangle((x - 1, base - 1, x + size + 1, base + 1), fill=(60, 60, 60))


def render_scene(
    index: int,
    n_classes: int = 2,
    *,
    seed: int = DEFAULT_SEED,
    split: str = "train",
    class_names: Iterable[str] | None = None,
) -> tuple[Image.Image, list[tuple[int, tuple[float, ...]]]]:
    """Render a deterministic scene and the pixel boxes of its sufficiently visible objects."""
    names = list(class_names) if class_names is not None else list(CLASS_NAMES[:n_classes])
    if not names or any(name not in CLASS_NAMES for name in names) or len(set(names)) != len(names):
        raise ValueError(f"class_names must be a non-empty subset of {CLASS_NAMES!r}")
    class_ids = {name: idx for idx, name in enumerate(names)}
    rng = _scene_rng(seed, split, index)

    sky, ground = rng.choice(BACKGROUNDS)
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=sky)
    draw = ImageDraw.Draw(img)
    horizon = rng.randint(60, 84)
    draw.rectangle((0, horizon, IMAGE_SIZE, IMAGE_SIZE), fill=ground)

    # Background details vary independently from the people and remain unlabeled.
    for _ in range(rng.randint(1, 3)):
        cloud_x = rng.randint(4, 94)
        cloud_y = rng.randint(4, max(6, horizon - 40))
        draw.ellipse((cloud_x, cloud_y, cloud_x + rng.randint(14, 30), cloud_y + 7), fill=(225, 229, 228))
    scaffold_y = rng.randint(18, 36)
    draw.rectangle((0, scaffold_y, IMAGE_SIZE, scaffold_y + rng.randint(2, 5)), fill=(115, 119, 123))
    for x in rng.sample(range(5, 119), 2):
        draw.rectangle((x, rng.randint(10, 20), x + rng.randint(2, 4), horizon), fill=(116, 117, 121))
    for _ in range(rng.randint(1, 4)):
        x = rng.randint(0, 118)
        y = rng.randint(horizon + 4, 124)
        draw.rectangle((x, y, min(127, x + rng.randint(3, 10)), min(127, y + rng.randint(1, 3))),
                       fill=rng.choice(((95, 116, 95), (135, 117, 92), (104, 109, 111))))
    for _ in range(rng.choice((0, 1, 2, 2, 3, 4))):
        _draw_distractor(draw, rng, horizon)

    workers: list[dict[str, Any]] = []
    for _ in range(rng.choice((1, 2, 2, 3, 3, 4))):
        far = rng.random() < 0.5
        scale = rng.uniform(0.26, 0.52) if far else rng.uniform(0.66, 1.05)
        feet = horizon + (rng.uniform(-4, 4) if far else rng.uniform(4, 40))
        workers.append({
            "cx": rng.uniform(-6, IMAGE_SIZE + 6),
            "top": feet - 69 * scale,
            "scale": scale,
            "feet": feet,
            "helmet": "helmet" in class_ids and rng.random() < 0.68,
            "vest": "vest" in class_ids and rng.random() < 0.64,
            "cap": rng.random() < 0.3,
            "skin": rng.choice(SKIN_COLORS),
            "shirt": rng.choice(SHIRT_COLORS),
        })
    workers.sort(key=lambda item: item["feet"])  # far people first, so nearer ones overlap them

    mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    mask_draw = ImageDraw.Draw(mask)
    objects: list[tuple[str, int, int]] = []  # class name, mask id, full pixel area
    for number, worker in enumerate(workers):
        colors = {"legs": (55, 65, 85), "arms": worker["shirt"], "shirt": worker["shirt"], "vest": VEST_COLOR,
                  "stripe": STRIPE_COLOR, "head": worker["skin"], "helmet": HELMET_COLOR, "hair": (60, 40, 30),
                  "cap": CAP_COLOR if worker["cap"] else (60, 40, 30)}
        helmet_id, vest_id = 2 * number + 1, 2 * number + 2
        ids = {"vest": vest_id, "stripe": vest_id, "helmet": helmet_id}
        geometry: dict[str, Any] = {"helmet": worker["helmet"], "vest": worker["vest"]}
        _draw_worker(draw, worker["cx"], worker["top"], worker["scale"], paint=colors.__getitem__, **geometry)
        _draw_worker(mask_draw, worker["cx"], worker["top"], worker["scale"],
                     paint=lambda part: ids.get(part, _OCCLUDER), **geometry)
        alone = Image.new("L", (IMAGE_SIZE + 2 * _PAD, IMAGE_SIZE + 2 * _PAD), 0)
        _draw_worker(ImageDraw.Draw(alone), worker["cx"] + _PAD, worker["top"] + _PAD, worker["scale"],
                     paint=lambda part: ids.get(part, _OCCLUDER), **geometry)
        histogram = alone.histogram()
        for class_name, object_id in (("helmet", helmet_id), ("vest", vest_id)):
            if geometry[class_name] and histogram[object_id]:
                objects.append((class_name, object_id, histogram[object_id]))

    boxes: list[tuple[int, tuple[float, ...]]] = []
    visible = mask.histogram()
    for class_name, object_id, full_area in objects:
        if visible[object_id] < MIN_VISIBLE_FRACTION * full_area:
            continue  # mostly hidden behind someone or outside the frame: not labeled
        bbox = mask.point(lambda value, wanted=object_id: 255 if value == wanted else 0).getbbox()
        if bbox is not None:
            boxes.append((class_ids[class_name], tuple(float(value) for value in bbox)))

    # Camera effects: uneven exposure, a little blur and sensor noise, all from the scene's own RNG.
    img = ImageEnhance.Brightness(img).enhance(rng.choice((0.5, 0.62, 0.75, 0.88, 1.0, 1.08)))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.choice((0.5, 0.8, 1.1))))
    amplitude = rng.choice((0, 8, 12, 16, 24))
    if amplitude:
        noise = Image.frombytes("L", (IMAGE_SIZE, IMAGE_SIZE), rng.randbytes(IMAGE_SIZE * IMAGE_SIZE))
        noise = noise.point(lambda value: 128 + round((value - 128) * amplitude / 128))
        img = ImageChops.add(img, Image.merge("RGB", (noise, noise, noise)), scale=1.0, offset=-128)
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
    rows = [f"{class_index} {_norm_box(box[0], box[1], box[2], box[3])}" for class_index, box in boxes]
    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return image_path, label_path, [class_index for class_index, _ in boxes]


def _profile_counts(profile: str | None, per_split: int | None,
                    split_counts: dict[str, int] | None = None) -> tuple[str, dict[str, int]]:
    if split_counts is not None:
        counts = {split: int(split_counts[split]) for split in ("train", "val", "test")}
        if any(value < 1 for value in counts.values()):
            raise ValueError("every split needs at least one image")
        return profile or "custom", counts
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
    split_counts: dict[str, int] | None = None,
) -> Path:
    """Create a deterministic, manifest-backed split dataset under ``root/name``.

    ``split_counts`` sets train/val/test sizes explicitly (the reference model's larger test set);
    ``profile`` then only names the result in the manifest."""
    names = list(class_names or CLASS_NAMES)
    if not names or any(class_name not in CLASS_NAMES for class_name in names) or len(set(names)) != len(names):
        raise ValueError(f"class_names must be a non-empty subset of {CLASS_NAMES!r}")
    profile_name, counts = _profile_counts(profile, per_split, split_counts)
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


class DatasetProfileMismatch(ValueError):
    """Existing learner inputs must never be silently rebuilt for another device."""


def _check_existing_profile(dataset: Path, profile: str | None) -> None:
    import json

    manifest_path = dataset / "dataset_manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, expected = _profile_counts(profile, None)
    if manifest.get("split_counts") != expected:
        raise DatasetProfileMismatch(
            "dataset_profile_mismatch: существующий набор содержит "
            f"{manifest.get('split_counts')}, выбранный профиль требует {expected}. "
            "Создайте новую попытку для выбранного устройства; прежние файлы сохранены."
        )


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
        _check_existing_profile(raw, profile)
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
        _check_existing_profile(target, profile)
        _refresh_data_yaml_path(target)
        return target
    if target.exists() and force:
        import shutil

        shutil.rmtree(target)
    return write_yolo_split_dataset(project, name=dataset_name, profile=profile, seed=seed)
