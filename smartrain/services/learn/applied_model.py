"""CPU-capable experimental protocol for Learn. Executed only in a local run worker."""
from __future__ import annotations

import io
import os
import shutil
import uuid
from unittest.mock import patch

from smartrain.core.training.managed_model_resolver import PINNED_MODELS, managed_runtime_model, verified_cached_model

from .applied_data import atomic, digest, fingerprint, pairs, read, require, safe, save, tray
from .applied_storage import discard_copies
from .diagnostics import Issues, issue


def config(params, *, names=None):
    size, epochs, conf = (params.get(k) for k in ("imgsz", "epochs", "conf"))
    checks = [
        ("names", names is None or params.get("names") == names, "Укажите названия классов в порядке паспорта."),
        ("imgsz", type(size) is int and size in (192, 320), "imgsz должен быть 192 или 320."),
        ("epochs", type(epochs) is int and 1 <= epochs <= 16, "epochs задаётся целым числом от 1 до 16."),
        ("conf", type(conf) in (float, int) and 0.01 <= conf <= 0.95, "conf должен лежать между 0.01 и 0.95."),
    ]
    findings = [issue("setting", "Настройки", message, f"Исправьте поле {field} в task.json.",
                      file="task.json", field=field) for field, valid, message in checks if not valid]
    if findings:
        raise Issues(findings)
    return dict(imgsz=size, epochs=epochs, conf=conf)


def weights(ws, record):
    path = safe(ws.state_dir, record["weights"])
    require(path.is_file() and path.suffix == ".pt" and len(path.parents) > 3 and path.parents[3] == ws.state_dir / "exp"
            and digest(path) == record["sha256"], "Веса отсутствуют или изменены. Повторите исходный опыт.")
    return path


def copy_input(src, dst, expected):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    require(digest(dst) == expected, "Снимки или метки изменились во время запуска.")
    if dst.suffix.lower() == ".txt":
        # Ultralytics parses label class ids with plain UTF-8. Preserve the learner's original bytes.
        dst.write_text(dst.read_text(encoding="utf-8-sig"), encoding="utf-8", newline="\n")


def check_copy_space(root, frames):
    # This is a lower bound. Checkpoints, logs and caches also require free space.
    size = sum(f[key].stat().st_size for f in frames if f["split"] in ("train", "val")
               for key in ("image", "label"))
    require(shutil.disk_usage(root).free >= size,
            f"Недостаточно места для копии train и val ({size:,} байт). "
            "Освободите место для копии и весов, затем повторите запуск.")


def train(ws, attempt, passport, frames, params, device):
    from ultralytics import __version__

    start = "yolo11n.pt"
    base = verified_cached_model(start, ws.root) or managed_runtime_model(start)
    require(base and digest(base) == PINNED_MODELS[start]["sha256"], "Подготовьте проверенные yolo11n.pt в Learn.")
    arguments = dict(imgsz=params["imgsz"], epochs=params["epochs"], seed=42, batch=4, workers=0,
                     plots=False, amp=False, device=device, deterministic=True, optimizer="AdamW",
                     lr0=0.001, mosaic=0.0, close_mosaic=0, fliplr=0.5, cache=False)
    spec = dict(attempt=attempt, version=passport["version"], start=start, start_sha256=digest(base),
                args=arguments, ultralytics=__version__)
    token = fingerprint(spec)
    index = safe(ws.state_dir, f"exp/cache/{token}.json")
    if index.exists() and os.environ.get("SMART_TRAIN_FORCE_RETRAIN") != "1":
        record = read(index.parent, index.name)
        if record.get("spec") == spec:
            try:
                weights(ws, record)
            except (OSError, ValueError):
                pass
            else:
                print("Повторная оценка сохранённых весов", record["weights"])
                return record

    discard_copies(ws)
    check_copy_space(ws.state_dir, frames)
    run = safe(ws.state_dir, f"exp/{uuid.uuid4().hex[:12]}")
    run.mkdir(parents=True, exist_ok=False)
    try:
        record = _fit(ws, run, base, passport, frames, arguments, spec)
    except BaseException:
        shutil.rmtree(run, ignore_errors=True)
        raise
    # Training is over, so the photo copies are no longer needed.
    shutil.rmtree(run / "data", ignore_errors=True)
    save(index, record)
    return record


def _fit(ws, run, base, passport, frames, arguments, spec):
    import yaml
    from ultralytics import YOLO

    # Private working copy: YOLO may create caches and repair JPEGs. Never pass it test or originals.
    data = run / "data"
    for i, frame in enumerate(frames):
        part = frame["split"]
        if part == "test":
            continue
        for key in ("image", "label"):
            src = frame[key]
            dst = data / part / (key+"s") / f"{i:06d}{src.suffix.lower()}"
            copy_input(src, dst, frame["sha256" if key == "image" else "label_sha256"])
    definition = dict(path=str(data), train="train/images", val="val/images", names=passport["names"])
    yaml_path = data / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(definition, allow_unicode=True), encoding="utf-8")
    print("Обучение", spec)
    # Detection training asks for a plotting font even with plots=False. Keep this worker offline.
    with patch("ultralytics.data.utils.check_font", return_value=None):
        model = YOLO(str(base))
        model.train(data=str(yaml_path), project=str(run), name="fit", exist_ok=True, **arguments)
    best = safe(run, "fit/weights/best.pt")
    require(best.is_file(), "Обучение не сохранило best.pt.")
    record = dict(spec=spec, weights=best.relative_to(ws.state_dir).as_posix(), sha256=digest(best))
    save(run / "source.json", record)
    return record


def counts(truth, predicted, matches):
    tp = len(matches)
    return dict(objects=len(truth), tp=tp, fp=len(predicted)-tp, fn=len(truth)-tp)


def add(counter, metrics):
    for k, v in metrics.items():
        counter[k] = counter.get(k, 0) + v


def rates(metrics):
    tp, fp, fn = (metrics[k] for k in ("tp", "fp", "fn"))
    metrics.update(precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None)


def score(records, names, topic):
    require(records, "Для оценки нужны снимки.")
    totals, groups, classes = {}, {}, {name: {} for name in names}
    complete = incomplete = accepted = rejected = 0
    for frame in records:
        truth, predictions = frame["truth"], frame["predictions"]
        matches = pairs(truth, predictions)
        frame["pairs"] = matches
        metrics = frame["counts"] = counts(truth, predictions, matches)
        add(totals, metrics)
        add(groups.setdefault(frame["group"], {}), dict(metrics, images=1))
        for i, name in enumerate(names):
            add(classes[name], counts([r for r in truth if r[0] == i], [r for r in predictions if r[0] == i],
                                      [m for m in matches if truth[m[1]][0] == i]))
        if topic == "tray":
            actual, decision = tray(truth, names), tray(predictions, names)
            complete += int(actual)
            incomplete += int(not actual)
            accepted += int(decision and not actual)
            rejected += int(actual and not decision)
            frame.update(complete=actual, accepted=decision)
    for metrics in [totals, *classes.values(), *groups.values()]:
        rates(metrics)
    result = dict(images=len(records), totals=totals, classes=classes, groups=groups,
                  example=max(records, key=lambda x: (x["counts"]["fn"]+x["counts"]["fp"], len(x["truth"]))))
    if topic == "tray":
        result["tray"] = dict(complete=complete, incomplete=incomplete, false_accepts=accepted,
                              false_rejects=rejected, false_accept_rate=accepted/incomplete if incomplete else None,
                              false_reject_rate=rejected/complete if complete else None)
    return result


def illustrate(folder, key, img, truth, predictions):
    from PIL import Image, ImageDraw
    with Image.open(img) as source:
        original = source.convert("RGB")
    original.thumbnail((960, 720))
    overlay = original.copy()
    draw = ImageDraw.Draw(overlay)
    for rows, color, prefix in ((truth, "#21e9b5", "T"), (predictions, "#ff942d", "P")):
        for i, row in enumerate(rows):
            xy = [round(n * original.size[j % 2]) for j, n in enumerate(row[1:5])]
            draw.rectangle(xy, outline=color, width=2)
            draw.text((xy[0]+1, max(0, xy[1]-13 if prefix == "T" else xy[3]-14)),
                      f"{prefix}{i} c{row[0]}" + (f" {row[5]:.2f}" if len(row) == 6 else ""),
                      fill=color, stroke_width=1, stroke_fill="black")
    for suffix, image in (("original", original), ("boxes", overlay)):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=94)
        atomic(safe(folder, f"preview/{key}_{suffix}.jpg"), buf.getvalue())


def evaluate(ws, folder, key, model_info, params, passport, frames, split, device):
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    path = weights(ws, model_info)
    model = YOLO(str(path))
    names = passport["names"]
    require(dict(model.names) == dict(enumerate(names)), "Имена или порядок классов модели не совпали с паспортом.")
    selected = [f for f in frames if f["split"] == split]
    records = []
    for frame in selected:
        # Passing pixels rather than a glob makes the evaluated set explicit, including empty frames.
        image = frame["image"]
        require(digest(image) == frame["sha256"], "Снимок изменился во время оценки.")
        with Image.open(image) as src:
            pixels = np.ascontiguousarray(np.array(src.convert("RGB"))[:, :, ::-1])
        result, = model.predict(source=pixels, imgsz=params["imgsz"], conf=params["conf"], iou=0.7,
                                device=device, verbose=False, save=False, max_det=300)
        boxes = result.boxes.cpu()
        predicted = [[int(c), *box, p] for c, box, p in zip(boxes.cls.tolist(), boxes.xyxyn.tolist(),
                                                             boxes.conf.tolist())]
        records.append(dict(frame=frame["frame"], group=frame["group"], sha256=frame["sha256"],
                            size=frame["size"], truth=frame["truth"], predictions=predicted))
    require(records, f"Нет кадров {split}.")
    if split == "new":
        report = {"example": records[0], "images": len(records)}
    else:
        report = score(records, names, passport["task"]["topic"])
    example = report["example"]
    photo = next(f["image"] for f in selected if f["sha256"] == example["sha256"])
    illustrate(folder, key, photo, example["truth"], example["predictions"])
    save(safe(folder, f"evidence/{key}.json"), records)
    report.update(model=model_info, parameters=params, split=split, version=passport["version"],
                  evaluation_device=device, evidence=f"evidence/{key}.json")
    print(key, split, report.get("totals", {}), "Пример:", example["frame"])
    return report
