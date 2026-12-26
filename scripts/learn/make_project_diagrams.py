"""Rebuild six data and decision diagrams for the personal project."""
from pathlib import Path
from xml.sax.saxutils import escape

DEST = Path(__file__).resolve().parents[2] / "smartrain/courses/illustrations"
INK, GREEN, AMBER, BLUE = "#193153", "#08705f", "#9d4418", "#255798"


def rect(x, y, w, h, color="#e5edf8", stroke="none"):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" stroke="{stroke}" stroke-width="3" fill="{color}"/>'


def text(x, y, words, color=INK, size=22):
    return f'<text x="{x}" y="{y}" text-anchor="middle" fill="{color}" font-size="{size}">{escape(words)}</text>'


def nut(x, y, color=GREEN):
    return (f'<g transform="translate({x} {y})"><path d="M-21 0 -11 -18 11 -18 21 0 11 18 -11 18Z" fill="{color}"/>'
            '<circle r="8" fill="white"/></g>')


def bolt(x, y):
    return (f'<path transform="translate({x} {y})" d="M-15 -19 H15 V-9 H6 V20 H-6 V-9 H-15Z" fill="{BLUE}"/>')


def diagram(name, title, caption, body):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 310" role="img" aria-labelledby="t d" '
           'font-family="Segoe UI, sans-serif" font-weight="600">\n'
           f'<title id="t">{escape(title)}</title><desc id="d">{escape(caption)}</desc>\n'
           + rect(0, 0, 980, 310, "#f7f9fd") + text(490, 38, title, INK, 26) + "\n"
           + "\n".join(body) + "\n" + text(490, 287, caption, INK, 19) + "\n</svg>\n")
    (DEST / f"own_{name}.svg").write_text(svg, encoding="utf-8", newline="\n")


def flow(name, title, caption, rows):
    body = []
    for i, row in enumerate(rows):
        x = i * 321 + 22
        body.extend([rect(x, 68, 294, 176), text(x+147, 111, row[0], BLUE, 24),
                     text(x+147, 163, row[1], INK, 20), text(x+147, 210, row[2], GREEN, 20)])
        if i < 2:
            body.append(text(x+307, 161, "→"))
    diagram(name, title, caption, body)


def main():
    body = []
    for j in range(2):
        x = 30 + 470*j
        body += [rect(x, 62, 448, 144), text(x+224, 245, ("4 + 4  ·  принять", "5 + 3  ·  отклонить")[j], (GREEN, AMBER)[j])]
        for i in range(8):
            body.append((bolt if i < 4+j else nut)(x+74+i % 4*100, 103+i//4*62))
    diagram("tray", "Проверка состава лотка", "Синие болты и зелёные гайки считаем отдельно.", body)
    flow("series", "Три независимые съёмки", "Все соседние кадры остаются в пределах одной группы.", [
        ("train", "стол у окна", "утро__01, утро__02"),
        ("val", "лоток под лампой", "день__01, день__02"),
        ("test", "другой стол", "вечер__01, вечер__02")])
    body = [rect(20, 62, 460, 184), rect(500, 62, 460, 184)]
    for x, name, first, second in [(250, "Меняем порог", "веса 1  →  conf 0,10", "веса 1  →  conf 0,25"),
                                   (730, "Меняем масштаб", "старт  →  192  →  веса 1", "старт  →  320  →  веса 2")]:
        body += [text(x, 108, name), text(x, 164, first, BLUE), text(x, 212, second, GREEN)]
    diagram("factors", "Что меняется между A и B", "Оцениваем оба варианта на одних и тех же кадрах val.", body)
    body = []
    for x, label, values in ((64, "Ложные рамки FP", (2, 5)), (529, "Пропуски FN", (4, 2))):
        body.append(text(x+180, 90, label))
        for i, n in enumerate(values):
            y = 110+68*i
            body += [text(x, y+28, "AB"[i]), rect(x+28, y, n*60, 39, (BLUE, GREEN)[i]), text(x+55+n*60, y+28, str(n))]
    diagram("delta", "Пять кадров с двенадцатью крышками", "Вариант B добавил три ложные рамки и сократил число пропусков на два.", body)
    flow("holdout", "Граница независимой проверки", "После подбора по test понадобится новая контрольная серия.", [
        ("Выбор по val", "сравнить A и B", "обосновать решение"),
        ("Фиксация", "веса, размер, порог", "выбор сохранён"),
        ("Контроль test", "измерить один вариант", "разобрать ошибки")])
    body = [rect(35, 65, 500, 183), nut(170, 155), nut(395, 155),
            rect(140, 125, 60, 60, "none", GREEN), rect(365, 125, 60, 60, "none", GREEN),
            rect(135, 120, 60, 60, "none", AMBER), rect(151, 136, 60, 60, "none", AMBER),
            text(132, 108, "P0", AMBER), text(210, 223, "P1", AMBER), text(404, 107, "T1", GREEN),
            text(102, 166, "T0", GREEN), text(736, 106, "P0 → T0   ·   TP = 1", GREEN),
            text(736, 163, "P1 без пары   ·   FP = 1", AMBER), text(736, 220, "T1 пропущена   ·   FN = 1", AMBER)]
    diagram("pairs", "Сопоставление по одной рамке на объект", "Зелёные T — разметка. Оранжевые P — прогнозы. У P0 уверенность выше.", body)


if __name__ == "__main__":
    main()
