"""Independent grading oracles. Keep answers here, outside the installed course."""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

COURSE = Path(__file__).resolve().parents[1] / "smartrain" / "courses"
CHECKS = {q["id"]: q for q in tomllib.loads((COURSE / "checks.toml").read_text("utf8"))["checks"]
          if q["kind"] == "quiz"}
pytestmark = pytest.mark.learn


def _yolo(label, width, height, left, top, right, bottom, digits):
    values = ((left+right)/(2*width), (top+bottom)/(2*height), (right-left)/width, (bottom-top)/height)
    return str(label) + " " + " ".join(f"{n:.{digits}f}" for n in values)


def _decimal(n):
    return f"{n:.2f}".replace(".", ",")


# One independently chosen meaning per question. Matching the displayed text,
# not the opaque option id, also checks shuffled choices and catches swapped labels.
MEANINGS = {
    "ml_01_neural_networks_practice": {
        "tensor_batch": str([4, 3, 128, 128]), "normalization": "Разделить каждый канал на 255",
        "conv_edge": "от тёмного к светлому", "small_detail": f"{40 * 64 // 640} пикселя",
        "inference": "Используются без изменения", "confidence": "Проверить ошибки на размеченных ночных кадрах",
    },
    "ml_01b_training_practice": {
        "epoch": f"{math.ceil(810 / 16)} итерация", "gradient_step": _decimal(.50 - .1 * .2),
        "val_role": "сравнить модели на отложенных данных", "overfit": "Эпохи 6–8",
        "best_checkpoint": "Эпоха 5", "test_leakage": "Настройки подстраиваются под примеры test",
    },
    "ml_02_vision_tasks_practice": {
        "whole_image": "Классификация", "boxes": "Детекция", "pixel_mask": "Семантическая сегментация",
        "instance_seg": "Экземплярная сегментация", "contours": "границы дефектов масками",
        "association": "сопоставить каски с головами",
    },
    "yolo_01_overview_practice": {
        "terms": "Семейство моделей, библиотека, веса", "model_classes": "в COCO нет отдельного класса каски",
        "train": "train", "predict": "predict", "nms": "удаления слабого дубликата",
        "cpu_baseline": "качество и время малой модели на CPU",
    },
    "ult_01_dataset_self": {
        "label_line": _yolo(1, 200, 100, 40, 20, 80, 60, 1), "split_path": "в train путь train/images",
        "names_order": "Каски и жилеты поменяются метками", "pixels_back": str((64-8, 32-16, 64+8, 32+16)),
        "empty_label": "Оставить кадр с пустой разметкой",
    },
    "ult_02_train_self": {
        "best_last": "Лучшая по метрике и последняя", "transfer": "выделяет общие признаки",
        "oom": "Уменьшить batch", "args_yaml": "В файле запуска args.yaml", "val_loss_up": "Возможно переобучение",
    },
    "ult_03_val_self": {
        "iou": _decimal(50 * 100 / (150 * 100)) + " — нет", "pr": f"precision {6/8}, recall {6/10}",
        "map_gap": "неточно ставит границы рамок", "conf_tradeoff": "Precision растёт, recall снижается",
        "val_vs_test": "Кадры test не участвовали в выборе",
    },
    "ult_04_predict_self": {
        "conf": "Низкий порог пропустил слабые рамки", "nms": "Сохранит рамку с оценкой 0,81",
        "threshold_choice": "меньшие пороги по recall на val", "iou_param": "порог перекрытия для NMS",
        "one_frame": "На этом снимке нет пропущенных касок",
    },
    "ult_05_export_self": {
        "onnx_contains": "Граф вычислений и параметры сети", "parity": "Входы подготовлены по-разному",
        "speed": "На целевом устройстве в рабочей среде", "imgsz_fixed": "отклонит тензор неверной формы",
        "keep_pt": "для дообучения и экспорта",
    },
    "st_01_workspace_self": {
        "source_of_truth": "В исходных метках raw_data/", "workspace_root": "Корнем станет текущая папка",
        "backup": "Исходники и отобранные модели", "deploy_twice": "Появятся недостающие каталоги",
        "where_written": "В runs/ и analytics/ соответственно",
    },
    "st_02_scan_self": {
        "paths": "Источник и рабочий набор", "class_ids": "vest",
        "frame_count": f"{12 * 3} разных кадров в трёх частях", "repeat_scan": "в final без добавлений",
    },
    "st_03_merge_self": {
        "remap": "1", "resplit": "Merge применил доли fusion-split",
        "partial": "примет часть касок за фон", "swap_names": "Каски с ID 0 стали жилетами",
    },
    "st_04_train_cli_self": {
        "metadata_args": "Сверить расхождение с журналом", "test_after_train": "тест завершился ошибкой",
        "batch_default": "Сверить batch в args.yaml и metadata", "epochs_completed": "Сверить статус обучения и журнал",
    },
    "st_05_analyze_self": {
        "fair": "сравнение на одном наборе", "missing": "Строку с пробелами или пропуск запуска",
        "noise": "Эффект пока неясен", "source_of_numbers": "Из отчётов и таблиц в runs/",
        "different_val": "нужны общие кадры оценки",
    },
    "st_06_test_registry_self": {
        "format": "Требуется оценка ONNX", "registry": "Модель связана с запуском в реестре",
        "threshold": "По val с учётом задачи", "test_changes_weights": "Нет, сохраняются метрики",
        "manifest": "По test_artifacts_manifest.json",
    },
    "lab_01_prep_self": {
        "balance_where": "Обучающую", "aug_order": "исключить утечку между частями",
        "vflip": "Отражение по вертикали", "oversample_risk": "запомнит повторяющиеся кадры",
        "seed": "Зафиксировать seed",
    },
    "lab_02_knobs_self": {
        "one_change": "выделить вклад параметра", "imgsz_cost": "Вырастет примерно вчетверо",
        "conclusion": "Для сравнения пока мало данных", "repeat": "Повторить оба варианта с разными seed",
        "batch_change": "Эффекты размера и batch смешаны",
    },
    "project_capstone_self": {
        "imgsz_fact": "Сверить запуск и исправить README", "synthetic": "Измерено качество на синтетике",
        "test_independence": "Нужна новая выборка для оценки", "checkpoint_run": "веса из описанного запуска",
        "next_step": "Измерить recall по классам на новых кадрах с камер",
    },
    "real_01_audit_self": {
        "corners": _yolo(1, 800, 400, 240, 80, 400, 200, 2), "blank": "Создать пустой одноимённый TXT",
        "same_part": "Разделить кадры по номерам опор",
    },
    "real_02_train_self": {
        "wrong_class": "TP 0, FP 1, FN 1", "objects": f"{6+3} головок", "fixed_weights": "Влияние порога на ошибки",
    },
    "real_03_diagnose_self": {
        "signed_delta": f"{1-4:+} и {5-2:+}".replace("-", "−"), "trade": "Оставить A из-за роста FP",
        "spent_control": "Оценить на новой отложенной серии",
    },
    "own_01_data_self": {
        "case_1": "Новые сцены из разных серий съёмки", "case_2": "Пустой TXT с именем снимка",
        "case_3": "Сравнить количества по классам",
    },
    "own_02_compare_self": {
        "case_1": "Изменилось правило отбора рамок", "case_2": "Плюс два пропуска",
        "case_3": "Сохранить оба и обосновать выбор",
    },
    "own_03_defend_self": {
        "case_1": "TP = 1, FP = 1, FN = 1", "case_2": "Взять новую контрольную серию",
        "case_3": "Нет данных для расчёта",
    },
}


def test_every_question_has_an_independent_answer():
    assert MEANINGS.keys() == CHECKS.keys()
    mandatory = [questions for key, questions in MEANINGS.items() if key.endswith("_practice")]
    assert [len(q) for q in mandatory] == [6] * 4


def _verify(question, expected):
    options = question["options"]
    assert len({o["text"] for o in options}) == len({o["id"] for o in options}) == 4
    assert question["explanation"].strip()
    exact = [o["id"] for o in options if expected == o["text"].rstrip(".")]
    matches = exact or [o["id"] for o in options if expected in o["text"]]
    assert matches == [question["correct"]], (question["id"], expected)
    for option in options:
        if option["id"] not in matches:
            assert option["hint"].strip() and option["why"].strip()


@pytest.mark.parametrize("key", MEANINGS)
def test_independent_lesson_key(key):
    questions = CHECKS[key]["questions"]
    assert len(questions) == len(MEANINGS[key])
    assert {q["id"] for q in questions} == MEANINGS[key].keys()
    for question in questions:
        _verify(question, MEANINGS[key][question["id"]])


def test_swapped_correct_option_is_detected():
    key = "ml_01b_training_practice"
    question = next(q for q in CHECKS[key]["questions"] if q["id"] == "epoch")
    wrong = next(o["id"] for o in question["options"] if "810" in o["text"])
    with pytest.raises(AssertionError):
        _verify({**question, "correct": wrong}, MEANINGS[key]["epoch"])


def _svg(stem, tag):
    return ET.parse(COURSE / "illustrations" / f"{stem}.svg").findall(f".//{{*}}{tag}")


def test_quiz_graph_has_same_data_as_table():
    table = CHECKS["ml_01b_training_practice"]["stimuli"][0]["table"]
    rows = [[float(v) for v in row] for row in table["rows"]]
    assert [r[0] for r in rows] == list(range(1, 9))
    assert min(rows, key=lambda x: x[2])[0] == 4
    assert max(rows, key=lambda x: x[3])[0] == 5
    lines = _svg("training_curve_quiz", "polyline")
    assert len(lines) == 3
    for series, line in enumerate(lines, start=1):
        points = [tuple(map(float, s.split(","))) for s in line.get("points").split()]
        assert len(points) == len(rows)
        for row, (x, y) in zip(rows, points):
            start, spacing, high, scale = (120, 57, 1.5, 160) if series < 3 else (657, 33, .8, 240)
            assert x == start + spacing * (row[0] - 1)
            assert y == pytest.approx(112 + (high - row[series])*scale, abs=.51)


def _rect(rect, left=0):
    x, y, w, h = (float(rect.get(k, 0)) for k in ("x", "y", "width", "height"))
    return round(x-left, 2), y, w, h


def _iou(first, second):
    x, y, w, h = first
    u, v, s, t = second
    overlap = max(0, min(x+w, u+s) - max(x, u)) * max(0, min(y+h, v+t) - max(y, v))
    return overlap / (w*h + s*t - overlap)


def test_overlap_is_calculated_from_visible_rectangles():
    boxes = [_rect(r) for r in _svg("iou_examples", "rect") if r.get("width") == "120"]
    assert len(boxes) == 6
    ratios = [_iou(a, b) for a, b in zip(boxes[::2], boxes[1::2])]
    assert [f"IoU = {v:.2f}" for v in ratios] == ["IoU = 0.72", "IoU = 0.30", "IoU = 0.07"]
    labels = [t.text for t in _svg("iou_examples", "text")]
    assert all(f"IoU = {v:.2f}" in labels for v in ratios)


def test_every_suppressed_candidate_has_a_matching_survivor_in_the_figure():
    kept, removed, shown = [], [], []
    for r in _svg("nms_before_after", "rect"):
        if r.get("stroke") not in {"#2563eb", "#db2777"}:
            continue
        after = float(r.get("x")) > 500
        box = _rect(r, 610 if after else 70)
        x, y, w, h = box
        assert 0 <= x < x+w <= 300 and 60 <= y < y+h <= 360
        group = shown if after else removed if r.get("stroke-dasharray") else kept
        group.append((r.get("stroke"), box))
    assert len(removed) == 7 and len(kept) == 4 and shown == kept
    for color, box in removed:
        assert any(c == color and _iou(box, b) > .5 for c, b in kept)
    for i, (color, box) in enumerate(kept):
        assert all(c != color or _iou(box, b) <= .5 for c, b in kept[i+1:])


def test_confidence_figure_scores_and_counts_follow_thresholds():
    scores = [.88, .65, .56, .36, .12, .05, .03]
    labels = _svg("conf_thresholds", "text")
    for x, threshold in zip((40, 360, 680), (.01, .25, .6)):
        expected = [n for n in scores if n > threshold]
        actual = [float(t.text) for t in labels if t.get("fill") == "#fff" and x <= float(t.get("x")) <= x+260]
        boxes = [r for r in _svg("conf_thresholds", "rect") if r.get("stroke") in {"#2563eb", "#db2777"}
                 and x <= float(r.get("x")) <= x+260]
        assert sorted(actual, reverse=True) == expected
        assert len(boxes) == len(expected)
        assert any(t.text.startswith(f"рамок: {len(expected)} ·") and float(t.get("x")) == x+130 for t in labels)


def test_applied_figures_are_linked_to_their_worked_examples():
    label = _yolo(1, 400, 200, 80, 40, 160, 120, 2)
    assert label in [node.text for node in _svg("real_label", "text")]
    assert label in (COURSE / "applied/real_01_audit.md").read_text("utf8")
    sizes = [f"{60 * width // 960} px" for width in (960, 320, 192)]
    assert [t.text for t in _svg("real_scale", "text") if t.text.endswith(" px") and t.text[0].isdigit()] == sizes
    scores = [(.95, True), (.82, True), (.75, False), (.55, True), (.32, False)]
    expected = ["отсев" if score <= cutoff else "TP" if ok else "FP"
                for cutoff in (.25, .6) for score, ok in scores]
    assert [t.text for t in _svg("real_threshold", "text") if t.text in {"TP", "FP", "отсев"}] == expected
    # FP and FN by day for A and B. The sums must agree with the counts above.
    labels = [int(t.text) for t in _svg("real_by_day", "text") if t.text.isdigit()]
    assert len(labels) == 8
    for i, decisions in enumerate((expected[:5], expected[5:])):
        assert labels[i] + labels[i+4] == decisions.count("FP")
        assert labels[i+2] + labels[i+6] == 4 - decisions.count("TP")
