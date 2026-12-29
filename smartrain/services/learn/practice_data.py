"""Translate verified course outputs to the public function input formats."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .practice import FIELDS, METRIC, best, dataset_row, matches, share, summarize
from .safe_paths import has_link_component, is_link_or_junction


def read(root, rel):
    path = root / rel
    if not path.is_file() or has_link_component(root, path) or is_link_or_junction(path):
        raise ValueError(f"Недоступен файл {rel}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def frame_labels(folder):
    result = {}
    for image in sorted((folder / "train/images").iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        label = folder / "train/labels" / (image.stem + ".txt")
        if has_link_component(folder, label) or not label.is_file():
            raise ValueError(f"Не найдена разметка {label.name}")
        result[image.name] = [int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines()
                              if line.strip()]
    if not result:
        raise ValueError("Нет изображений train")
    return result


def real_cases(unit, root: Path, phase, *, archived=False):
    """Reuse the same inputs for a normal check and for a verified legacy receipt."""
    transfer = phase == "transfer"

    def require(actual, expected, label):
        if not archived and not matches(actual, expected):
            raise ValueError(f"{label}: сверьте расчёт с исходными данными и проверьте формат ответа.")

    if unit == "ult_02_train":
        import yaml
        opts = yaml.safe_load((root / "runs/detect/learn_train/args.yaml").read_text(encoding="utf-8"))
        options = {k: opts[k] for k in ("data", "imgsz", "epochs", "batch", "device")}
        model = str(opts["model"])
        yield "train_model", [dict(weights=model, options=options)], 2.5, [["model", model], ["train", options]]
    if unit == "ult_03_val":
        info = read(root, "runs/detect/learn_val/validation_report.json")
        opts = dict(imgsz=info["imgsz"], device=info["device"], data="dataset/data.yaml")
        yield "evaluate", [info["checkpoint"], opts], "metrics", [["model", info["checkpoint"]], ["val", opts]]
        rows = info["per_class"]
        args = [[r["class_id"] for r in rows], [[r[f] for f in FIELDS] for r in rows],
                {r["class_id"]: r["name"] for r in rows}]
        yield "class_metrics", args, rows, []
    if unit == "ult_04_predict":
        report = read(root, "runs/detect/learn_predict_comparison/prediction_report.json")
        for group in ("baseline", "selected"):
            data = report[group]
            frames = {row["name"]: [b["class_id"] for b in row["boxes"]] for row in data["frames"]}
            expected = summarize(frames)
            require(data.get("summary"), expected, "Сводка предсказаний " + group)
            yield "summarize", [frames], expected, []
    if unit == "st_02_scan":
        data = read(root, "datasets/datasets_info.json")
        key = "learn_transfer" if transfer else "learn_demo"
        row = dataset_row(data, key)
        if not archived:
            require(read(root, "scan_answer.json"), row, "scan_answer.json")
        yield "read_dataset", [data, key], row, []
    if unit == "st_05_analyze":
        pair = read(root, "analytics/comparison_runs.json")
        names = {Path(v).name for v in pair.values()}
        with (root / "analytics/runs_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["run_name"] in names]
        if len(rows) != 2 or len({r["dataset_hash"] for r in rows}) != 1:
            raise ValueError("Нужны два запуска одного набора")
        digest = rows[0]["dataset_hash"]
        metric = METRIC.replace("best", "last") if transfer else METRIC
        yield "select_run", [rows, metric, digest], best(rows, metric, digest), []
    if unit == "lab_01_prep":
        for key, path in [("before", "raw_data/prep_source"), ("after", "datasets/prep_demo")]:
            labels = frame_labels(root / path)
            expected = share(labels, 1)
            if not archived:
                require(read(root, "shares.json")[key], expected, "Доля кадров " + key)
            yield "frame_share", [labels, 1], expected, []
    if unit == "lab_02_knobs":
        runs = read(root, "runs/detect/knob_comparison.json")["runs"]
        rows = [dict(imgsz=r["imgsz"], time_s=r["time_s"], map50=r["metrics"]["mAP50(B)"]) for r in runs]
        if not archived:
            require(read(root, "series.json"), rows, "series.json")
        sizes = [r["imgsz"] for r in rows]
        yield "run_series", [sizes, {str(r["imgsz"]): r for r in rows}], rows, [["run", s] for s in sizes]
