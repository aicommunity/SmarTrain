"""Regenerate six numerical examples for the NPU-BOLT lessons, without reading any test image.

From the repository root run python scripts/learn/make_applied_illustrations.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.learn.make_illustrations import INK, MONO, MUTED, PALETTE, Svg, save  # noqa: E402

TEAL, AMBER = "#047857", "#b45309"


def hardware(svg: Svg, x: int, y: int, radius: int, *, nut: bool) -> None:
    h = round(0.866 * radius)
    svg.path(f"M{x-radius},{y} l{radius/2},-{h} h{radius} l{radius/2},{h} "
             f"l-{radius/2},{h} h-{radius} Z", fill="#cbd5e1", stroke=MUTED, sw=2)
    if nut:
        svg.add(f'<circle cx="{x}" cy="{y}" r="{radius * .42}" fill="#f8fafc" stroke="{MUTED}" stroke-width="2"/>')


def real_label() -> None:
    svg = Svg(920, 342, "Проверка координат гайки", "Кадр 400 × 200. Гайка в рамке от (80, 40) до (160, 120).")
    svg.text(460, 36, "Два угла → центр и размеры → доли кадра", size=21, weight=700)
    svg.rect(48, 82, 400, 200, fill="#fff", stroke=MUTED)
    for x in range(40, 400, 40):
        svg.line(48+x, 83, 48+x, 281, stroke="#e2e8f0", sw=1)
    for y in range(40, 200, 40):
        svg.line(49, 82+y, 447, 82+y, stroke="#e2e8f0", sw=1)
    svg.text(48, 71, "(0, 0)", size=13, fill=MUTED)
    svg.text(248, 308, "400 px", size=15, fill=MUTED)
    svg.text(24, 184, "200", size=14, fill=MUTED)
    hardware(svg, 168, 162, 40, nut=True)
    svg.rect(128, 122, 80, 80, stroke=TEAL, sw=3)
    svg.text(120, 112, "(80, 40)", size=14, fill=TEAL, weight=700)
    svg.text(214, 219, "(160, 120)", size=14, fill=TEAL, weight=700)
    svg.add(f'<circle cx="168" cy="162" r="4" fill="{INK}"/>')
    svg.line(172, 162, 237, 162, sw=1)
    svg.text(242, 168, "Центр (120, 80)", size=16, anchor="start")
    svg.panel(480, 69, 411, 235, "blue", "Класс 1  ·  bolt_nut")
    for i, (name, px, side) in enumerate([("x", 120, 400), ("y", 80, 200), ("w", 80, 400), ("h", 80, 200)]):
        svg.text(685, 134 + i*29, f"{name} = {px:3} / {side} = {px / side:.2f}", family=MONO, size=17)
    svg.rect(525, 244, 320, 40, fill=INK, rx=8)
    svg.text(685, 270, "1 0.30 0.40 0.20 0.40", family=MONO, size=18, fill="#fff")
    save("real_label.svg", svg)


def real_groups() -> None:
    svg = Svg(920, 308, "Разбиение по датам", "Учебный пример. Во второй серии четвёртый кадр ошибочно в train.")
    svg.text(460, 36, "Одна дата съёмки — одна часть набора", size=21, weight=700)
    for x, label in ((281, "Назначения до проверки"), (715, "После сверки дат")):
        svg.text(x, 77, label, size=17, weight=600, fill=MUTED)
    for i, split in enumerate(("train", "val")):
        y = 98 + 74*i
        svg.text(66, y+31, f"День {i+1}", size=17, weight=700)
        for offset in (120, 554):
            for j in range(4):
                edited = bool(i and j == 3)
                original = edited and offset == 120
                name = "train" if original else split
                x = offset+j*83
                ink = svg.panel(x, y, 74, 50, "blue" if name == "train" else "green", rx=8)
                svg.text(x+37, y+31, name, size=17, weight=600, family=MONO, fill=ink)
                if edited:
                    svg.rect(x-4, y-4, 82, 58, stroke=AMBER, rx=10, sw=3)
        svg.arrow(465, y+25, 529, y+25)
    svg.text(460, 268, "В этой задаче известна одна ошибка. Исправляем только назначение одного снимка.", fill=MUTED)
    save("real_groups.svg", svg)


def real_scale() -> None:
    svg = Svg(920, 325, "Ширина гайки на входе", "При ширине 960, 320 и 192 пикселя гайка занимает 60, 20 и 12 пикселей.")
    svg.text(460, 36, "Одна гайка при трёх размерах входа", size=21, weight=700)
    for i, size in enumerate((960, 320, 192)):
        x = 26 + 295*i
        width = 60*size//960
        svg.panel(x, 60, 278, 201, ("slate", "blue", "indigo")[i], f"Кадр  ·  {size} px")
        # A common magnification of 2 SVG units per model pixel.
        hardware(svg, x+139, 158, width, nut=True)
        svg.line(x+139-width, 219, x+139+width, 219, sw=2)
        for end in (-width, width):
            svg.line(x+139+end, 214, x+139+end, 224)
        svg.text(x+139, 245, f"{width} px", size=17, weight=700)
    svg.text(460, 295, "Ширина детали = 60 × ширина входа / 960. Фрагменты показаны при одном увеличении.", fill=MUTED)
    save("real_scale.svg", svg)


def real_pairs() -> None:
    svg = Svg(920, 345, "Неверный класс", "Головка найдена. Гайку приняли за головку. Получается TP 1, FP 1, FN 1.")
    svg.text(460, 36, "Две рамки и два объекта. Сколько совпадений?", size=21, weight=700)
    for i in range(2):
        x = 62 + i*427
        svg.rect(x, 62, 370, 210, fill="#fff", stroke="#cbd5e1", rx=12)
        hardware(svg, x+96, 167, 61, nut=bool(i))
        svg.rect(x+35, 113, 122, 108, stroke=TEAL, sw=3)
        svg.text(x+35, 102, f"T{i}   c{i}", weight=700, size=16, fill=TEAL, anchor="start")
        svg.rect(x+43, 119, 122, 108, stroke=AMBER, sw=3, dash="7 4")
        svg.text(x+43, 249, f"P{i}   c0", weight=700, size=16, fill=AMBER, anchor="start")
        svg.text(x+264, 133, "Гайка" if i else "Головка", size=18, weight=700)
        svg.text(x+264, 173, "Классы разные" if i else "Пара T0 и P0", size=16)
        svg.text(x+264, 211, "FP + FN" if i else "TP", size=20, weight=700, fill=AMBER if i else TEAL)
    svg.text(460, 309, "T — разметка, P — предсказание. Класс c0 — головка, c1 — гайка.", size=16, fill=MUTED)
    save("real_pairs.svg", svg)


def real_threshold() -> None:
    svg = Svg(920, 366, "Два порога", "При переходе с 0,25 на 0,60 исчезают одна верная и одна ложная рамки.")
    svg.text(460, 36, "Пять предсказаний на четыре эталона", size=21, weight=700)
    scores = ((.95, True), (.82, True), (.75, False), (.55, True), (.32, False))
    for j, (score, matched) in enumerate(scores):
        x = 219+j*137
        ink = svg.panel(x, 68, 120, 75, "green" if matched else "amber", f"{score:.2f}".replace(".", ","))
        svg.text(x+60, 125, "есть пара" if matched else "нет пары", size=15, fill=ink)
    svg.text(116, 113, "Уверенность", size=16, fill=MUTED)
    for i, threshold in enumerate((.25, .60)):
        y = 168+i*58
        svg.text(116, y+26, f"conf = {threshold:.2f}".replace(".", ","), size=17, weight=600)
        for j, (score, matched) in enumerate(scores):
            x = 219+j*137
            result = ("TP" if matched else "FP") if score > threshold else "отсев"
            color = {"TP": "green", "FP": "amber", "отсев": "slate"}[result]
            ink = svg.panel(x, y, 120, 40, color, rx=8)
            svg.text(x+60, y+26, result, size=16, weight=700, fill=ink)
    svg.text(460, 315, "Пропуски = 4 − число пар. После смены порога их стало два вместо одного.", size=16, fill=MUTED)
    save("real_threshold.svg", svg)


def real_by_day() -> None:
    svg = Svg(920, 335, "Сравнение съёмок", "В первой серии стало на одну ложную рамку меньше. Во второй на один пропуск больше.")
    svg.text(460, 36, "Где именно изменился результат?", size=21, weight=700)
    for i, (label, a, b) in enumerate((("День 1", (2, 0), (1, 0)), ("День 2", (0, 1), (0, 2)))):
        x = 25 + i*447
        svg.panel(x, 64, 422, 218, "slate", label + "  ·  два объекта")
        for j, (values, kind) in enumerate(zip(zip(a, b), ("FP", "FN"))):
            y = 132+j*77
            svg.text(x+48, y+17, kind, size=18, weight=700)
            for k, n in enumerate(values):
                yy = y-12+k*27
                color = PALETTE["blue" if k == 0 else "violet"][2]
                svg.text(x+116, yy+15, "AB"[k], size=15, weight=700, fill=color)
                svg.rect(x+143, yy, 212, 19, fill="#e2e8f0", rx=4)
                if n:
                    svg.rect(x+143, yy, 106*n, 19, fill=color, rx=4)
                svg.text(x+376, yy+15, n, size=16, weight=700, fill=color)
    svg.text(460, 311, "A — исходный порог 0,25. B — порог 0,60. Разница по всей валидации для FP равна −1, для FN равна +1.", fill=MUTED)
    save("real_by_day.svg", svg)


FIGURES = (real_label, real_groups, real_scale, real_pairs, real_threshold, real_by_day)

if __name__ == "__main__":
    for figure in FIGURES:
        figure()
