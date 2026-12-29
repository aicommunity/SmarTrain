"""Read local captures without modifying them. No discovery outside the selected attempt."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import uuid
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .credits import digest
from .diagnostics import Issues, issue
from .resources import course_resource_path
from .safe_paths import has_link_component, is_link_or_junction

REAL = course_resource_path("assets/learn_real")
SPLITS = ("train", "val", "test")
IMAGES = {".png", ".jpg", ".jpeg"}
SYSTEM_FILES = {"desktop.ini", "thumbs.db", ".ds_store"}
EXERCISES = ("missing", "duplicate", "format", "empty")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prose(data, *keys):
    for key in keys:
        v = data.get(key)
        require(isinstance(v, str) and len("".join(v.split())) >= 15 and len(set(v.casefold())) >= 6,
                f"Раскройте «{key}» своими словами (от 15 знаков без пробелов).")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def safe(root, rel):
    p = root / rel
    require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and ":" not in str(rel)
            and not has_link_component(root, p), f"Недопустимый путь или ссылка: {rel}")
    return p


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(content)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, data):
    atomic(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def read(root, rel):
    path = safe(root, rel)
    require(path.is_file(), f"Отсутствует {rel}. Сначала выполните запуск.")
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{rel}: проверьте JSON и кодировку UTF-8. {exc}") from exc
    require(isinstance(obj, dict), f"{rel}: нужен объект JSON.")
    return obj


def labels(path, count):
    require(path.is_file(), f"Отсутствует {path.name}. Для пустого кадра оставьте пустой TXT.")
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        msg = f"{path.name}, строка {i}: нужен номер класса и четыре нормированные координаты YOLO."
        parts = line.split()
        require(len(parts) == 5 and parts[0].isdecimal() and int(parts[0]) < count, msg)
        try:
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            raise ValueError(msg) from None
        require(all(math.isfinite(a) for a in (x, y, w, h)) and 0 < w <= 1 and 0 < h <= 1
                and w/2 - 1e-6 <= x <= 1 - w/2 + 1e-6 and h/2 - 1e-6 <= y <= 1 - h/2 + 1e-6,
                f"{path.name}, строка {i}: рамка вне кадра или нулевая площадь.")
        row = [int(parts[0]), x-w/2, y-h/2, x+w/2, y+h/2]
        require(row not in rows, f"{path.name}, строка {i}: дубликат рамки.")
        rows.append(row)
    return rows


def iou(a, b):
    def area(r):
        return max(0, r[3] - r[1]) * max(0, r[4] - r[2])
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2]))
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def pairs(truth, predicted, threshold=0.5):
    """Match by descending confidence, then largest IoU. Stable ties use original indexes."""
    available = set(range(len(truth)))
    result = []
    for i in sorted(range(len(predicted)), key=lambda k: -predicted[k][5]):
        row = predicted[i]
        overlap, j = max(((iou(row, truth[j]), -j) for j in available if truth[j][0] == row[0]),
                         default=(0, 0))
        if overlap >= threshold:
            available.remove(-j)
            result.append([i, -j, overlap])
    return result


def exercises():
    manifest = read(REAL, "manifest.json")
    frames = manifest["frames"]
    cases = {f["exercise"]: f for f in frames if f.get("exercise") in EXERCISES}
    groups, split = {}, {}
    for part in ("train", "val"):
        choices = defaultdict(list)
        for f in frames:
            if f["image"].startswith(part + "/") and not f.get("exercise"):
                choices[str(f["group"])].append(Path(f["image"]).stem)
        group, names = max(choices.items(), key=lambda row: len(row[1]))
        for name in sorted(names)[:4]:
            groups[name], split[name] = group, part
    return cases, groups, split


def prepare(folder, ident):
    if ident in ("real_01_audit", "own_01_data"):
        shutil.copyfile(course_resource_path("assets/annotate.html"), folder / "annotate.html")
    if ident == "real_01_audit":
        cases, groups, split = exercises()
        (folder / "samples").mkdir()
        for case in EXERCISES:
            frame = cases[case]
            shutil.copyfile(safe(REAL, frame["image"]), folder / "samples" / (case + ".jpg"))
            lines = safe(REAL, frame["label"]).read_text(encoding="utf-8-sig").splitlines()
            if case == "missing":
                lines.pop()
            elif case == "duplicate":
                lines.append(lines[0])
            elif case == "format":
                lines[0] = lines[0].replace(" ", ",", 1)
            (folder / (case + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        split[next(k for k in reversed(split) if split[k] == "val")] = "train"
        save(folder / "task.json", dict(groups=groups, split=split))
    if ident == "own_01_data":
        for split in SPLITS:
            for part in ("images", "labels"):
                (folder / "source" / split / part).mkdir(parents=True, exist_ok=True)
    if ident == "own_03_defend":
        (folder / "new").mkdir()


def audit(folder):
    task = read(folder, "task.json")
    cases, groups, split = exercises()
    findings = []
    if task.get("groups") != groups:
        findings.append(issue("groups", "Серии съёмки", "Изменились даты съёмки в groups.",
                              "Верните исходные даты. Распределение кадров меняется только в split.",
                              file="task.json", field="groups"))
    if task.get("split") != split:
        findings.append(issue("split", "Серии съёмки", "Проверьте split в task.json по дате съёмки.",
                              "Сгруппируйте кадры по дате из groups. В split оставьте всю дату в той части, "
                              "где уже находится большинство её кадров.", file="task.json", field="split"))
    hints = {
        "missing": "Откройте samples/missing.jpg в разметчике. Перенесите рамку пропущенного объекта в TXT.",
        "duplicate": "Сопоставьте строки с объектами на фото и удалите повторяющуюся рамку.",
        "format": "Разделите номер класса и четыре координаты пробелами. Десятичный разделитель — точка.",
        "empty": "Если на фото нет целевых объектов, сохраните пустой TXT без строки с нулями.",
    }
    frames = []
    for name in EXERCISES:
        ref = cases[name]
        img = safe(folder, f"samples/{name}.jpg")
        if not img.is_file() or digest(img) != ref["image_sha256"]:
            findings.append(issue("image", "Разметка", f"Отсутствует или изменено samples/{name}.jpg.",
                                  "Восстановите исходный снимок из новой попытки этого урока."))
            continue
        expected = labels(safe(REAL, ref["label"]), 2)
        filename = name + ".txt"
        try:
            actual = labels(safe(folder, filename), 2)
            require(len(actual) == len(expected) == len(pairs(expected, [r+[1] for r in actual], 0.7)),
                    f"{filename}: сверьте число, класс и границы объектов на фото (IoU от 0,70).")
        except (ValueError, OSError) as exc:
            message = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) else (
                f"Не удалось прочитать {filename} в UTF-8.")
            match = re.search(r"строка (\d+)", message)
            findings.append(issue("annotation", "Разметка", message, hints[name], file=filename,
                                  **({"line": int(match[1])} if match else {})))
            continue
        frames.append(dict(frame=name, image=img, truth=actual))
    if findings:
        raise Issues(findings)
    return frames


def entries(root, rel, extensions):
    parent = safe(root, rel)
    require(parent.is_dir(), f"Создайте папку {rel}.")
    out = {}
    for path in sorted(parent.iterdir()):
        require(not is_link_or_junction(path) and path.is_file(), f"Недопустимая ссылка или папка {path.name}")
        if path.name.lower() in SYSTEM_FILES:
            continue
        require(path.suffix.lower() in extensions, f"Неподдерживаемый файл в {rel}: {path.name}")
        require(path.stem.casefold() not in out, f"Две версии файла {path.name}.")
        out[path.stem.casefold()] = path
    require(out, f"Добавьте файлы в {rel}.")
    return out


def inspect_image(path):
    from PIL import Image
    try:
        with Image.open(path) as src:
            require(16 <= min(src.size) and src.width * src.height <= 50_000_000,
                    f"{path.name}: подготовьте рабочую копию от 16 пикселей по стороне до 50 Мп.")
            require(src.getexif().get(274, 1) == 1, f"{path.name}: примените поворот EXIF перед разметкой.")
            rgb = src.convert("RGB")
            pixels = pixel_id(rgb)
            thumbnail = list(rgb.convert("L").resize((9, 8)).tobytes())
            pattern = sum(1 << (i*8+j) for i in range(8) for j in range(8)
                          if thumbnail[i*9+j] > thumbnail[i*9+j+1])
            return list(src.size), pixels, pattern
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Изображение {path.name} повреждено или слишком велико.") from exc


def validate_names(names):
    require(isinstance(names, list) and names and all(isinstance(s, str) and s.strip() == s
            and s and s.isprintable() and "/" not in s and "\\" not in s for s in names)
            and len({s.casefold() for s in names}) == len(names), "Заполните names разными именами классов по порядку.")


def pixel_id(rgb):
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


@lru_cache(maxsize=1)
def real_hashes():
    return {inspect_image(safe(REAL, frame["image"]))[1] for frame in read(REAL, "manifest.json")["frames"]}


@lru_cache(maxsize=1)
def demo_hashes():
    """Recreate the built-in synthetic frames only for uploads of that exact size."""
    from PIL import Image

    from .demo_dataset import CLASS_NAMES, DEFAULT_SEED, render_scene

    hashes = set()
    for split, count in (("train", 240), ("val", 64), ("test", 64)):
        for index in range(count):
            image, _ = render_scene(index, seed=DEFAULT_SEED, split=split, class_names=CLASS_NAMES)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=94, optimize=False)
            hashes.add(pixel_id(image))
            buf.seek(0)
            with Image.open(buf) as stored:
                hashes.add(pixel_id(stored.convert("RGB")))
    return hashes


def personal(path, size, pixels):
    require(pixels not in real_hashes(), f"{path.name}: замените учебный кадр своим.")
    if size == [128, 128]:
        require(pixels not in demo_hashes(), f"{path.name}: замените синтетический пример своим снимком.")


def tray(rows, names):
    return Counter(names[r[0]] for r in rows) == {"bolt": 4, "nut": 4}


def _validate_task(task):
    findings = []

    def problem(field, message):
        findings.append(issue("task", "Описание задачи", message, f"Исправьте поле {field} в task.json.",
                              file="task.json", field=field))

    try:
        validate_names(task.get("names"))
    except ValueError as exc:
        problem("names", str(exc))
    else:
        if task.get("topic") == "tray" and set(task["names"]) not in ({"bolt", "nut"}, {"bolt", "nut", "washer"}):
            problem("names", "Для tray укажите bolt, nut и при необходимости washer.")
    if task.get("topic") not in ("tray", "sort", "home", "custom"):
        problem("topic", "Выберите topic: tray, sort, home, custom.")
    for field in ("user", "rule", "miss_cost", "false_alarm_cost"):
        try:
            prose(task, field)
        except ValueError as exc:
            problem(field, str(exc))
    if task.get("own_photos") is not True:
        problem("own_photos", "Подтвердите own_photos только для своих снимков.")
    if findings:
        raise Issues(findings)


def capture(folder=None):
    """Return a versioned inventory and per-image objects. Never substitute one split for another."""
    import yaml
    manifest = read(REAL, "manifest.json")
    root = folder / "source" if folder else REAL
    task = read(folder, "task.json") if folder else {"names": manifest["names"], "topic": "course"}
    names = task.get("names")
    if folder:
        _validate_task(task)
        require(not is_link_or_junction(root), "Рабочая папка source не должна быть ссылкой.")
        yaml_path = safe(root, "data.yaml")
        if yaml_path.exists():
            try:
                definition = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
            except yaml.YAMLError as exc:
                raise ValueError("Проверьте синтаксис source/data.yaml.") from exc
            require(isinstance(definition, dict) and definition.get("names") in (names, dict(enumerate(names)))
                    and definition.get("nc", len(names)) == len(names)
                    and all(definition.get(k) in (k + "/images", "./" + k + "/images") for k in SPLITS),
                    "Сверьте классы и отдельные train, val, test в source/data.yaml с task.json.")
    else:
        validate_names(names)
        require(yaml.safe_load(safe(REAL, "data.yaml").read_text(encoding="utf-8"))["names"] == names,
                "Имена в паспорте и data.yaml различаются.")
    expected = {f["image"]: f for f in manifest["frames"]}
    excluded = {f["image_sha256"] for f in expected.values()}
    frames, groups, seen, by_split, inventory = [], {}, {}, {}, []
    warnings, patterns = [], []
    for split in SPLITS:
        images = entries(root, split + "/images", IMAGES)
        annotations = entries(root, split + "/labels", {".txt"})
        require(images.keys() == annotations.keys(), f"{split}: проверьте пары снимок/TXT. Расхождения: "
                + ", ".join(sorted(images.keys() ^ annotations.keys())[:5]))
        counts = Counter()
        for key, img in images.items():
            label = annotations[key]
            image_id = img.relative_to(root).as_posix()
            label_id = label.relative_to(root).as_posix()
            ih, lh = digest(img), digest(label)
            if folder:
                group, sep, number = img.stem.partition("__")
                require(group.strip() and sep and number.strip(), f"{img.name}: нужно имя серия__номер.jpg.")
                group = group.casefold().strip()
                require(ih not in excluded, f"{img.name}: замените учебный кадр своим.")
            else:
                ref = expected.get(image_id, {})
                require((ih, lh, label_id) == (ref.get("image_sha256"), ref.get("label_sha256"), ref.get("label")),
                        f"Нарушена целостность учебной подборки: {image_id}.")
                group = str(ref["group"])
            require(groups.setdefault(group, split) == split, f"Съёмка {group} встречается в разных частях.")
            size, pixels, pattern = inspect_image(img)
            if folder:
                personal(img, size, pixels)
            require(pixels not in seen, f"Дубликат снимка {img.name} и {seen.get(pixels)}.")
            seen[pixels] = img.name
            if folder:
                similar = next((name for p, name in patterns if (p ^ pattern).bit_count() <= 4), None)
                if similar:
                    warnings.append([similar, img.name])
                patterns.append((pattern, img.name))
            truth = labels(label, len(names))
            counts.update(names[row[0]] for row in truth)
            frames.append(dict(frame=img.stem, split=split, group=group, image=img, label=label, truth=truth,
                               pixels=pixels, size=size, sha256=ih, label_sha256=lh))
            inventory.append(dict(image=image_id, label=label_id, split=split, group=group, size=size,
                                  image_sha256=ih, label_sha256=lh, objects=len(truth)))
        if split != "test":
            require(set(counts) == set(names), f"{split}: нужны примеры классов {', '.join(sorted(set(names)-set(counts)))}.")
        if task["topic"] == "tray":
            states = {tray(f["truth"], names) for f in frames if f["split"] == split}
            require(states == {True, False},
                    f"{split}: нужны и полный лоток (4 болта, 4 гайки), и хотя бы один с нарушением комплекта.")
        by_split[split] = dict(images=len(images), objects={n: counts[n] for n in names},
                               empty=sum(not f["truth"] for f in frames if f["split"] == split))
    if folder is None:
        require(len(inventory) == len(expected), "Неполная учебная подборка.")
    version = fingerprint([task, inventory])
    passport = dict(version=version, task=task, names=names, groups=groups, splits=by_split,
                    similar=warnings, frames=inventory)
    return passport, frames
