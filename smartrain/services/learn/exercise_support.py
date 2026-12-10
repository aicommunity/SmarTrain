"""Report formatting shared by course examples; never substitutes missing metrics with zero."""

from __future__ import annotations

import math


def finite_number(value, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"Ultralytics вернул некорректное значение {name}={value!r}")
    return number


def detection_summary(results, names) -> tuple[dict, list[dict]]:
    box = getattr(results, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics не вернул метрики обнаружения")
    metrics = {"precision": finite_number(box.mp, "precision"), "recall": finite_number(box.mr, "recall"),
               "map50": finite_number(box.map50, "mAP50"), "map50_95": finite_number(box.map, "mAP50-95")}
    mapping = names if isinstance(names, dict) else dict(enumerate(names))
    indexes = [int(value) for value in getattr(box, "ap_class_index", [])]
    rows = []
    for class_id, class_name in sorted((int(key), str(value)) for key, value in mapping.items()):
        if class_id not in indexes:
            continue
        values = box.class_result(indexes.index(class_id))
        rows.append({"class_id": class_id, "name": class_name, **{
            key: finite_number(value, f"{class_name}.{key}")
            for key, value in zip(("precision", "recall", "map50", "map50_95"), values)
        }})
    return metrics, rows
