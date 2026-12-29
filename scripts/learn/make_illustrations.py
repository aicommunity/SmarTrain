"""Generate Learn course illustrations (SVG) into smartrain/courses/illustrations.

Run from the repository root:  python scripts/learn/make_illustrations.py
The output is deterministic. Scene-based figures embed frames of the synthetic demo dataset
(smartrain.services.learn.demo_dataset.render_scene), so pictures match what learners see.
"""

from __future__ import annotations

import base64
import html
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from smartrain.services.learn.demo_dataset import IMAGE_SIZE, render_scene  # noqa: E402

OUT = ROOT / "smartrain" / "courses" / "illustrations"

FONT = "Segoe UI, Arial, sans-serif"
MONO = "Consolas, 'Cascadia Mono', monospace"
BG, INK, MUTED, LINE = "#f8fafc", "#0f172a", "#475569", "#64748b"
PALETTE = {
    "blue": ("#dbeafe", "#60a5fa", "#1e3a8a"),
    "indigo": ("#e0e7ff", "#818cf8", "#3730a3"),
    "violet": ("#ede9fe", "#a78bfa", "#5b21b6"),
    "green": ("#dcfce7", "#4ade80", "#166534"),
    "amber": ("#fef3c7", "#f59e0b", "#92400e"),
    "red": ("#fee2e2", "#f87171", "#991b1b"),
    "slate": ("#f1f5f9", "#94a3b8", "#334155"),
}
CLASS_NAMES = ["helmet", "vest"]
CLASS_COLORS = ["#2563eb", "#db2777"]
GT_COLOR, PRED_COLOR = "#16a34a", "#dc2626"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, width: int, height: int, title: str, desc: str) -> None:
        self.width, self.height, self.title, self.desc = width, height, title, desc
        self.parts: list[str] = []
        self.defs: list[str] = []
        self._clip = 0

    def add(self, fragment: str) -> None:
        self.parts.append(fragment)

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=2, rx=0, dash=None, opacity=None, extra=""):
        attrs = [f'x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" fill="{fill}"']
        if rx:
            attrs.append(f'rx="{fmt(rx)}"')
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{fmt(sw)}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        self.add(f"<rect {' '.join(attrs)} {extra}/>")

    def text(self, x, y, value, size=15, weight=400, fill=INK, anchor="middle", family=None, italic=False):
        style = f' font-family="{family}"' if family else ""
        slant = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{style}{slant}>{esc(value)}</text>')

    def lines(self, x, y, values, size=14, line_height=None, **kw):
        line_height = line_height or size * 1.35
        for index, value in enumerate(values):
            self.text(x, y + index * line_height, value, size=size, **kw)

    def line(self, x1, y1, x2, y2, stroke=LINE, sw=2, dash=None, arrow=False):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        self.add(f'<path d="M{fmt(x1)} {fmt(y1)}L{fmt(x2)} {fmt(y2)}" stroke="{stroke}" stroke-width="{fmt(sw)}" '
                 f'fill="none"{extra}{marker}/>')

    def arrow(self, x1, y1, x2, y2, stroke=LINE, sw=3):
        self.line(x1, y1, x2, y2, stroke=stroke, sw=sw, arrow=True)

    def path(self, d, stroke=LINE, sw=2, fill="none", dash=None, opacity=None, arrow=False):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' opacity="{opacity}"' if opacity is not None else ""
        extra += ' marker-end="url(#arrow)"' if arrow else ""
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{fmt(sw)}" fill="{fill}"{extra}/>')

    def panel(self, x, y, w, h, color="blue", title=None, title_size=17, rx=16):
        fill, stroke, ink = PALETTE[color]
        self.rect(x, y, w, h, fill=fill, stroke=stroke, rx=rx)
        if title:
            self.text(x + w / 2, y + 28, title, size=title_size, weight=700, fill=ink)
        return ink

    def image(self, x, y, w, h, png: bytes) -> None:
        data = base64.b64encode(png).decode("ascii")
        self.add(f'<image x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" '
                 f'preserveAspectRatio="none" style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>')

    def clip(self, x, y, w, h, rx=0) -> str:
        self._clip += 1
        ident = f"clip{self._clip}"
        self.defs.append(f'<clipPath id="{ident}"><rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" '
                         f'height="{fmt(h)}" rx="{fmt(rx)}"/></clipPath>')
        return ident

    def render(self) -> str:
        defs = ('<marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">'
                f'<path d="M0 0L10 5 0 10z" fill="{LINE}"/></marker>' + "".join(self.defs))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" role="img" '
                f'aria-labelledby="title desc" font-family="{FONT}">\n'
                f'  <title id="title">{esc(self.title)}</title>\n  <desc id="desc">{esc(self.desc)}</desc>\n'
                f'  <defs>{defs}</defs>\n'
                f'  <rect width="{self.width}" height="{self.height}" rx="24" fill="{BG}"/>\n  '
                + "\n  ".join(self.parts) + "\n</svg>\n")


# ------------------------------------------------------------------ scene helpers

def scene_png(index: int, size: int = IMAGE_SIZE, brightness: float = 1.0, downsample: int | None = None) -> bytes:
    img, _ = render_scene(index)
    if downsample:
        img = img.resize((downsample, downsample), Image.BILINEAR)
    if brightness != 1.0:
        img = img.point(lambda value: max(0, min(255, int(value * brightness))))
    img = img.resize((size, size), Image.NEAREST)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def scene_boxes(index: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    _, boxes = render_scene(index)
    return [(cls, tuple(value / IMAGE_SIZE for value in box)) for cls, box in boxes]  # type: ignore[misc]


def place(box, x, y, size):
    x1, y1, x2, y2 = box
    return x + x1 * size, y + y1 * size, x + x2 * size, y + y2 * size


def draw_box(svg: Svg, x1, y1, x2, y2, color, label=None, dashed=False, sw=3, label_below=False):
    svg.rect(x1, y1, x2 - x1, y2 - y1, stroke=color, sw=sw, dash="6 4" if dashed else None)
    if label:
        width = 7.4 * len(label) + 10
        ty = y2 if label_below else y1 - 18
        svg.rect(x1 - sw / 2, ty, width, 18, fill=color, rx=3)
        svg.text(x1 + 4, ty + 13.5, label, size=12, weight=700, fill="#fff", anchor="start")


def scene_frame(svg: Svg, index, x, y, size, *, boxes=True, labels=True, brightness=1.0, caption=None):
    svg.image(x, y, size, size, scene_png(index, brightness=brightness))
    svg.rect(x, y, size, size, stroke="#cbd5e1", sw=2)
    if boxes:
        for cls, box in scene_boxes(index):
            draw_box(svg, *place(box, x, y, size), CLASS_COLORS[cls], CLASS_NAMES[cls] if labels else None)
    if caption:
        svg.text(x + size / 2, y + size + 24, caption, size=15, weight=600, fill=MUTED)


def save(name: str, svg: Svg) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(svg.render(), encoding="utf-8", newline="\n")


def chart_axes(svg: Svg, x, y, w, h, xlabel, ylabel, xticks=(), yticks=()):
    svg.line(x, y + h, x + w, y + h, stroke=LINE)
    svg.line(x, y, x, y + h, stroke=LINE)
    for value, label in xticks:
        px = x + value * w
        svg.line(px, y + h, px, y + h + 5, stroke=LINE)
        svg.text(px, y + h + 20, label, size=12, fill=MUTED)
    for value, label in yticks:
        py = y + h - value * h
        svg.line(x - 5, py, x, py, stroke=LINE)
        svg.line(x, py, x + w, py, stroke="#e2e8f0", sw=1)
        svg.text(x - 9, py + 4, label, size=12, fill=MUTED, anchor="end")
    svg.text(x + w / 2, y + h + 42, xlabel, size=13, fill=MUTED)
    svg.add(f'<text transform="translate({fmt(x - 46)} {fmt(y + h / 2)}) rotate(-90)" font-size="13" '
            f'fill="{MUTED}" text-anchor="middle">{esc(ylabel)}</text>')


def polyline(points, x, y, w, h, xmax, ymax, ymin=0.0):
    coords = []
    for px, py in points:
        coords.append(f"{fmt(x + px / xmax * w)} {fmt(y + h - (py - ymin) / (ymax - ymin) * h)}")
    return "M" + "L".join(coords)


def legend(svg: Svg, x, y, items, size=13):
    for index, (color, label, dashed) in enumerate(items):
        ly = y + index * 22
        svg.line(x, ly, x + 28, ly, stroke=color, sw=3, dash="6 4" if dashed else None)
        svg.text(x + 36, ly + 4, label, size=size, anchor="start", fill=INK)


# ------------------------------------------------------------------ ml_01: how a network sees

def pixels_matrix() -> None:
    svg = Svg(980, 420, "Изображение — это таблица чисел",
              "Фрагмент кадра с каской увеличен до отдельных пикселей; каждый пиксель хранит три числа R, G, B.")
    img, boxes = render_scene(0)
    helmet = next(box for cls, box in boxes if cls == 0)
    x0, y0 = int(helmet[0]) + 1, int(helmet[1]) + 2
    # Highlight the fragment pixel closest to the helmet colour, so the RGB panel describes the helmet.
    from smartrain.services.learn.demo_dataset import HELMET_COLOR
    hr, hc = min(((r, c) for r in range(6) for c in range(6)),
                 key=lambda rc: sum((a - b) ** 2 for a, b in zip(img.getpixel((x0 + rc[1], y0 + rc[0])), HELMET_COLOR)))
    svg.image(30, 60, 280, 280, scene_png(0))
    svg.rect(30, 60, 280, 280, stroke="#cbd5e1")
    k = 280 / IMAGE_SIZE
    svg.rect(30 + x0 * k, 60 + y0 * k, 6 * k, 6 * k, stroke="#dc2626", sw=3)
    svg.text(170, 40, "Кадр 128 × 128 пикселей", size=16, weight=700)
    svg.arrow(30 + (x0 + 6) * k + 6, 60 + (y0 + 3) * k, 362, 200)
    cell = 38
    gx, gy = 370, 86
    svg.text(gx + 3 * cell, 40, "Фрагмент 6 × 6", size=16, weight=700)
    for row in range(6):
        for col in range(6):
            r, g, b = img.getpixel((x0 + col, y0 + row))
            svg.rect(gx + col * cell, gy + row * cell, cell, cell, fill=f"#{r:02x}{g:02x}{b:02x}", stroke="#fff", sw=1)
    svg.rect(gx + hc * cell, gy + hr * cell, cell, cell, stroke="#dc2626", sw=3)
    r, g, b = img.getpixel((x0 + hc, y0 + hr))
    svg.arrow(gx + (hc + 1) * cell + 4, gy + (hr + 0.5) * cell, 640, 160)
    svg.text(790, 40, "Один пиксель = три числа", size=16, weight=700)
    for index, (name, value, color) in enumerate((("R", r, "#dc2626"), ("G", g, "#16a34a"), ("B", b, "#2563eb"))):
        py = 78 + index * 62
        svg.rect(650, py, 280, 50, fill="#fff", stroke=color, rx=10)
        svg.text(675, py + 32, name, size=22, weight=800, fill=color)
        svg.text(790, py + 32, f"{value}  из 0…255", size=19, weight=600, anchor="middle")
    svg.lines(790, 290, ["Весь кадр — тензор формы", "[3, 128, 128]: каналы × высота × ширина.",
                         "Пачка из 8 кадров: [8, 3, 128, 128]."], size=15, fill=MUTED)
    svg.text(490, 400, "Нейросеть получает только эти числа — смысла «каска» в них нет, его нужно выучить по примерам.",
             size=15, fill=INK, weight=600)
    save("pixels_matrix.svg", svg)


def convolution_filter() -> None:
    svg = Svg(980, 400, "Свёртка находит локальный узор",
              "Фильтр 3×3 скользит по фрагменту яркостей и даёт большой отклик там, где яркость резко меняется — на краю объекта.")
    patch = [[30, 30, 30, 200, 200] for _ in range(5)]
    kernel = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    out = [[sum(kernel[i][j] * patch[r + i][c + j] for i in range(3) for j in range(3)) for c in range(3)] for r in range(3)]
    cell = 46

    def grid(x, y, values, title, shade=None, highlight=None, color="#0f172a"):
        svg.text(x + len(values[0]) * cell / 2, y - 16, title, size=16, weight=700)
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                fill = "#fff"
                if shade == "gray":
                    tone = max(0, min(255, int(value)))
                    fill = f"#{tone:02x}{tone:02x}{tone:02x}"
                elif shade == "heat":
                    level = min(1.0, abs(value) / 680)
                    fill = f"rgb({int(255 - 30 * level)},{int(255 - 180 * level)},{int(255 - 200 * level)})"
                svg.rect(x + c * cell, y + r * cell, cell, cell, fill=fill, stroke="#cbd5e1", sw=1)
                ink = "#fff" if shade == "gray" and value < 120 else color
                svg.text(x + c * cell + cell / 2, y + r * cell + 29, value, size=15, weight=600, fill=ink)
        if highlight:
            r0, c0, size = highlight
            svg.rect(x + c0 * cell, y + r0 * cell, size * cell, size * cell, stroke="#dc2626", sw=4)

    grid(40, 90, patch, "Яркость пикселей", shade="gray", highlight=(0, 1, 3))
    svg.text(420, 220, "×", size=40, weight=700, fill=LINE)
    grid(470, 136, kernel, "Фильтр «вертикальный край»", color="#5b21b6")
    svg.arrow(620, 205, 690, 205)
    grid(720, 136, out, "Карта признаков", shade="heat", highlight=(0, 1, 1))
    svg.lines(490, 340, ["В красной рамке: 30·(−1)+30·0+200·1 + … = 680 — сильный отклик: здесь край.",
                         "Над однородной областью сумма близка к 0. Обучение само подбирает числа в фильтрах."],
              size=15, fill=INK)
    save("convolution_filter.svg", svg)


def image_axes() -> None:
    svg = Svg(720, 395, "Начало координат", "Ось X идёт вправо, ось Y вниз.")
    svg.rect(100, 54, 530, 265, fill="#eef2ff", stroke="#94a3b8")
    svg.arrow(100, 54, 665, 54)
    svg.arrow(100, 54, 100, 363)
    svg.text(63, 39, "(0, 0)", size=21, weight=700)
    svg.text(675, 36, "X", size=22, weight=700)
    svg.text(73, 368, "Y", size=22, weight=700)
    svg.text(624, 36, "200", size=17)
    svg.text(66, 323, "100", size=17)
    svg.rect(206, 107, 106, 106, stroke="#047857", sw=4, fill="#ccfbf1")
    svg.text(206, 95, "(40, 20)", size=19, weight=600)
    svg.text(315, 240, "(80, 60)", size=19, weight=600)
    svg.text(259, 168, "(60, 40)", size=19, weight=700)
    svg.text(481, 154, "Центр рамки", size=18)
    svg.text(481, 184, "X = 60, Y = 40", size=20, weight=700)
    svg.text(364, 366, "Размер кадра 200 × 100 пикселей", size=20)
    save("image_axes.svg", svg)


def feature_hierarchy() -> None:
    svg = Svg(980, 330, "От пикселей к объектам",
              "Ранние слои реагируют на края и цвета, средние — на части объектов, поздние — на целые объекты.")
    stages = [("Пиксели", "входной тензор", "slate"), ("Края и цвета", "ранние слои", "blue"),
              ("Части", "средние слои", "indigo"), ("Объекты", "поздние слои и голова", "violet")]
    for index, (title, subtitle, color) in enumerate(stages):
        x = 30 + index * 240
        ink = svg.panel(x, 60, 200, 200, color, title)
        svg.text(x + 100, 290, subtitle, size=14, fill=MUTED)
        if index < 3:
            svg.arrow(x + 206, 160, x + 234, 160)
        cx, cy = x + 100, 160
        if index == 0:
            for r in range(5):
                for c in range(5):
                    tone = 60 + (r * 37 + c * 53) % 180
                    svg.rect(cx - 60 + c * 24, cy - 50 + r * 24, 22, 22, fill=f"rgb({tone},{tone},{min(255, tone + 30)})")
        elif index == 1:
            for k, angle in enumerate((0, 45, 90, 135)):
                ox, oy = cx - 45 + (k % 2) * 90, cy - 30 + (k // 2) * 70
                dx, dy = 28 * math.cos(math.radians(angle)), 28 * math.sin(math.radians(angle))
                svg.line(ox - dx, oy - dy, ox + dx, oy + dy, stroke=ink, sw=5)
            svg.rect(cx - 12, cy - 12, 24, 24, fill="#f59e0b")
        elif index == 2:
            svg.path(f"M{cx - 60} {cy - 10}A30 30 0 0 1 {cx - 0} {cy - 10}Z", fill="#f2c424", stroke="none")
            svg.text(cx - 30, cy + 20, "купол", size=13, fill=ink)
            for k in range(3):
                svg.rect(cx + 15, cy - 45 + k * 18, 50, 8, fill="#e2e8f0" if k % 2 else "#f58020")
            svg.text(cx + 40, cy + 20, "полосы", size=13, fill=ink)
        else:
            svg.rect(cx - 70, cy - 55, 64, 40, stroke=CLASS_COLORS[0], sw=4)
            svg.text(cx - 38, cy - 28, "helmet", size=13, weight=700, fill=CLASS_COLORS[0])
            svg.rect(cx - 20, cy - 5, 90, 60, stroke=CLASS_COLORS[1], sw=4)
            svg.text(cx + 25, cy + 30, "vest", size=13, weight=700, fill=CLASS_COLORS[1])
    svg.text(490, 32, "Каждый следующий слой собирает признаки из признаков предыдущего", size=16, weight=700)
    save("feature_hierarchy.svg", svg)


# ------------------------------------------------------------------ ml_01_training

def training_loop() -> None:
    svg = Svg(980, 520, "Один шаг обучения",
              "Батч проходит через сеть, предсказания сравниваются с разметкой, loss даёт градиенты, веса сдвигаются на шаг. Цикл повторяется.")
    cx, cy, rx, ry = 490, 250, 330, 165
    hw, hh = 110, 38
    steps = [("Батч примеров", "картинки + разметка", "slate"), ("Прямой проход", "сеть считает предсказания", "blue"),
             ("Сравнение", "предсказание vs разметка", "indigo"), ("Loss", "одно число: насколько плохо", "red"),
             ("Градиенты", "куда двигать каждый вес", "amber"), ("Обновление", "вес −= шаг × градиент", "green")]
    positions = []
    for index in range(len(steps)):
        angle = -math.pi / 2 + index * 2 * math.pi / len(steps)
        positions.append((cx + rx * math.cos(angle), cy + ry * math.sin(angle)))

    def edge(px, py, dx, dy):
        t = min(hw / abs(dx) if dx else 1e9, hh / abs(dy) if dy else 1e9)
        return px + dx * t, py + dy * t

    for index, ((title, subtitle, color), (px, py)) in enumerate(zip(steps, positions)):
        ink = svg.panel(px - hw, py - hh, 2 * hw, 2 * hh, color)
        svg.text(px, py - 6, title, size=17, weight=700, fill=ink)
        svg.text(px, py + 18, subtitle, size=13, fill=MUTED)
        nx, ny = positions[(index + 1) % len(positions)]
        dx, dy = nx - px, ny - py
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        sx, sy = edge(px, py, dx, dy)
        ex, ey = edge(nx, ny, -dx, -dy)
        svg.arrow(sx + ux * 6, sy + uy * 6, ex - ux * 10, ey - uy * 10)
    svg.text(cx, cy - 8, "×  тысячи шагов", size=20, weight=800, fill=INK)
    svg.text(cx, cy + 20, "батч за батчем, эпоха за эпохой", size=14, fill=MUTED)
    svg.text(cx, 500, "При инференсе работает только «Прямой проход»: loss, градиенты и обновление не нужны.",
             size=15, weight=600, fill=INK)
    save("training_loop.svg", svg)


def helmet_resolution() -> None:
    """Keep the field of view fixed. Magnification makes lost pixels visible."""
    svg = Svg(980, 408, "Одна каска при трёх размерах входа",
              "На одном кадре ширина каски уменьшается с 22 до 11 и 5,5 пикселя.")
    index = 3
    helmet = next(box for cls, box in scene_boxes(index) if cls == 0)
    for column, side in enumerate((128, 64, 32)):
        x, y, size = 50 + column * 315, 58, 250
        svg.text(x + size / 2, 36, f"{side} × {side}", size=19, weight=700)
        svg.image(x, y, size, size, scene_png(index, size=side, downsample=side))
        svg.rect(x, y, size, size, stroke="#cbd5e1")
        x1, y1, x2, y2 = place(helmet, x, y, size)
        # Outside the object, so the outline never paints over the helmet.
        svg.rect(x1 - 4, y1 - 4, x2 - x1 + 8, y2 - y1 + 8, stroke="#fff", sw=5)
        svg.rect(x1 - 4, y1 - 4, x2 - x1 + 8, y2 - y1 + 8, stroke="#1e3a8a", sw=2)
        px = fmt((helmet[2] - helmet[0]) * side).replace(".", ",")
        svg.text(x + size / 2, 341, f"Ширина каски ≈ {px} px", size=17, weight=700, fill="#1e3a8a")
    svg.text(490, 383, "Рамка отмечает левую каску. Все три изображения увеличены до одного размера для сравнения.",
             fill=MUTED, size=15)
    save("helmet_resolution.svg", svg)


def learning_rate_steps() -> None:
    svg = Svg(980, 390, "Шаг обучения: слишком маленький, подходящий, слишком большой",
              "На кривой loss от значения веса показаны три последовательности шагов градиентного спуска с разным learning rate.")
    panels = [("Слишком маленький", 0.08, "amber", "медленно: тысячи шагов"),
              ("Подходящий", 0.35, "green", "быстро и устойчиво"),
              ("Слишком большой", 1.05, "red", "скачет и расходится")]
    for index, (title, lr, color, note) in enumerate(panels):
        x, y, w, h = 40 + index * 315, 90, 270, 220
        ink = svg.panel(x - 10, y - 30, w + 20, h + 80, color, title)
        loss = lambda value: (value - 0.0) ** 2  # noqa: E731
        curve = [(-2 + 4 * t / 60, loss(-2 + 4 * t / 60)) for t in range(61)]
        svg.path(polyline([(px + 2, py) for px, py in curve], x, y + 20, w, h - 40, 4, 4.2), stroke=LINE, sw=2)
        value, points = -1.8, []
        for _ in range(7):
            points.append(value)
            value = value - lr * 2 * value
        for step, value in enumerate(points):
            vx = x + (max(-2, min(2, value)) + 2) / 4 * w
            vy = y + 20 + (h - 40) - min(4.2, loss(value)) / 4.2 * (h - 40)
            if step:
                prev = points[step - 1]
                pvx = x + (max(-2, min(2, prev)) + 2) / 4 * w
                pvy = y + 20 + (h - 40) - min(4.2, loss(prev)) / 4.2 * (h - 40)
                svg.line(pvx, pvy, vx, vy, stroke=ink, sw=2, dash="4 3")
            svg.add(f'<circle cx="{fmt(vx)}" cy="{fmt(vy)}" r="5" fill="{ink}"/>')
        svg.text(x + w / 2, y + h + 34, note, size=14, fill=MUTED)
    svg.text(490, 34, "Ось X — значение веса, ось Y — loss; точки — последовательные шаги обучения", size=15, fill=MUTED)
    save("learning_rate_steps.svg", svg)


def train_val_curves() -> None:
    svg = Svg(980, 420, "Переобучение на графике loss",
              "Loss на train продолжает падать, loss на val после двадцатой эпохи начинает расти. Лучшая эпоха — минимум val loss.")
    x, y, w, h = 110, 50, 600, 280
    epochs = range(0, 51)
    train = [(e, 1.25 * math.exp(-e / 9) + 0.08 - 0.0004 * e) for e in epochs]
    val = [(e, 1.25 * math.exp(-e / 9) + 0.2 + 0.00055 * max(0, e - 14) ** 2) for e in epochs]
    best = min(val, key=lambda item: item[1])
    chart_axes(svg, x, y, w, h, "эпоха", "loss",
               xticks=[(e / 50, str(e)) for e in (0, 10, 20, 30, 40, 50)],
               yticks=[(v / 1.4, f"{v:.1f}") for v in (0.2, 0.6, 1.0, 1.4)])
    bx = x + best[0] / 50 * w
    svg.rect(bx, y, x + w - bx, h, fill="#fee2e2", opacity=0.55)
    svg.text((bx + x + w) / 2, y + 22, "зона переобучения", size=14, weight=700, fill="#991b1b")
    svg.path(polyline(train, x, y, w, h, 50, 1.4), stroke="#2563eb", sw=3)
    svg.path(polyline(val, x, y, w, h, 50, 1.4), stroke="#dc2626", sw=3)
    by = y + h - best[1] / 1.4 * h
    svg.add(f'<circle cx="{fmt(bx)}" cy="{fmt(by)}" r="7" fill="#16a34a"/>')
    svg.text(bx, by + 30, f"лучшая эпоха {best[0]} → best.pt", size=14, weight=700, fill="#166534")
    legend(svg, 740, 90, [("#2563eb", "loss на train", False), ("#dc2626", "loss на val", False)])
    svg.lines(740, 170, ["Модель всё лучше помнит", "обучающие картинки,", "но хуже обобщает на новые.",
                         "", "Что помогает:", "• больше разнообразных данных", "• аугментации",
                         "• ранняя остановка (patience)", "• модель поменьше"], size=14, anchor="start", fill=INK)
    save("train_val_curves.svg", svg)


def data_splits() -> None:
    svg = Svg(980, 300, "Три части датасета",
              "Train для обновления весов, val для выбора настроек и лучшей эпохи, test для одной итоговой оценки.")
    parts = [("train · 70 %", 0.7, "blue", ["на этих картинках", "обновляются веса"]),
             ("val · 20 %", 0.2, "amber", ["по ним выбирают", "настройки и best.pt"]),
             ("test · 10 %", 0.1, "green", ["один раз в конце:", "честная оценка"])]
    x = 40
    for title, share, color, notes in parts:
        w = 900 * share
        ink = svg.panel(x, 70, w - 6, 70, color, rx=10)
        svg.text(x + w / 2 - 3, 112, title, size=17 if share > 0.15 else 14, weight=700, fill=ink)
        svg.lines(x + w / 2 - 3, 175, notes, size=14 if share > 0.15 else 12, fill=MUTED)
        x += w
    svg.text(490, 40, "Одни и те же снимки не должны попадать в разные части", size=17, weight=700)
    svg.text(490, 262, "Если подбирать параметры по test, он превращается во второй val и перестаёт быть независимой проверкой.",
             size=14, fill="#991b1b", weight=600)
    save("data_splits.svg", svg)


# ------------------------------------------------------------------ ml_02

def _helmet_mask(svg: Svg, x1, y1, x2, y2, color):
    base = y2
    rx, ry = (x2 - x1) / 2, (y2 - y1)
    svg.path(f"M{fmt(x1)} {fmt(base)}A{fmt(rx)} {fmt(ry)} 0 0 1 {fmt(x2)} {fmt(base)}Z", stroke="none",
             fill=color, opacity=0.6)


def scene_three_tasks() -> None:
    svg = Svg(980, 420, "Один кадр — три разные задачи",
              "Классификация даёт метку всему кадру, детекция — рамки объектов, сегментация — пиксели каждого объекта.")
    index, size = 1, 260
    titles = [("Классификация", "что на кадре?"), ("Детекция", "что и где?"), ("Сегментация", "какие пиксели?")]
    for column, (title, question) in enumerate(titles):
        x = 40 + column * 320
        svg.text(x + size / 2, 40, title, size=18, weight=700)
        svg.text(x + size / 2, 62, question, size=14, fill=MUTED)
        svg.image(x, 80, size, size, scene_png(index))
        svg.rect(x, 80, size, size, stroke="#cbd5e1")
        if column == 0:
            svg.rect(x + 10, 90, 240, 58, fill="#ffffffee", rx=8)
            svg.text(x + 20, 113, "нарушение: да  0.87", size=15, weight=700, anchor="start", fill="#991b1b")
            svg.text(x + 20, 136, "нарушение: нет 0.13", size=15, anchor="start", fill=MUTED)
        for cls, box in scene_boxes(index):
            x1, y1, x2, y2 = place(box, x, 80, size)
            if column == 1:
                draw_box(svg, x1, y1, x2, y2, CLASS_COLORS[cls], f"{CLASS_NAMES[cls]} 0.9")
            elif column == 2:
                if cls == 0:
                    _helmet_mask(svg, x1, y1, x2, y2, CLASS_COLORS[0])
                else:
                    svg.rect(x1, y1, x2 - x1, y2 - y1, fill=CLASS_COLORS[1], opacity=0.55)
    notes = ["ответ на весь кадр, без координат", "класс + уверенность + прямоугольник", "маска повторяет форму объекта"]
    for column, note in enumerate(notes):
        svg.text(40 + column * 320 + size / 2, 372, note, size=14, fill=INK, weight=600)
    svg.text(490, 404, "Разметка дорожает слева направо: метка кадра → рамки → контуры по пикселям", size=14, fill=MUTED)
    save("scene_three_tasks.svg", svg)


def semantic_vs_instance() -> None:
    svg = Svg(980, 380, "Семантическая и экземплярная сегментация",
              "В семантической все жилеты одного цвета; в экземплярной у каждого жилета свой номер и маска.")
    index, size = 3, 260
    for column, (title, note) in enumerate((("Семантическая", "класс для каждого пикселя: «жилет» — и всё"),
                                            ("Экземплярная", "отдельная маска для каждого объекта: жилет №1, №2"))):
        x = 90 + column * 440
        svg.text(x + size / 2, 40, title, size=18, weight=700)
        svg.image(x, 60, size, size, scene_png(index))
        svg.rect(x, 60, size, size, stroke="#cbd5e1")
        vest_number = 0
        for cls, box in scene_boxes(index):
            if cls != 1:
                continue
            vest_number += 1
            x1, y1, x2, y2 = place(box, x, 60, size)
            color = CLASS_COLORS[1] if column == 0 else ("#7c3aed" if vest_number == 1 else "#0891b2")
            svg.rect(x1, y1, x2 - x1, y2 - y1, fill=color, opacity=0.6)
            if column == 1:
                svg.text((x1 + x2) / 2, (y1 + y2) / 2 + 6, f"№{vest_number}", size=16, weight=800, fill="#fff")
        svg.text(x + size / 2, 350, note, size=14, fill=MUTED)
    save("semantic_vs_instance.svg", svg)


# ------------------------------------------------------------------ yolo_01

def yolo_grid_nms() -> None:
    svg = Svg(980, 420, "Как YOLO находит объекты за один проход",
              "Сеть делит кадр на сетку, в каждой ячейке предсказывает рамки с уверенностью; NMS оставляет по одной рамке на объект.")
    index, size = 0, 280
    boxes = scene_boxes(index)
    for column, title in enumerate(("1. Сетка и кандидаты", "2. После порога conf и NMS")):
        x = 60 + column * 520
        svg.text(x + size / 2, 40, title, size=18, weight=700)
        svg.image(x, 60, size, size, scene_png(index))
        svg.rect(x, 60, size, size, stroke="#cbd5e1")
        if column == 0:
            for k in range(1, 4):
                svg.line(x + k * size / 4, 60, x + k * size / 4, 60 + size, stroke="#ffffffaa", sw=1.5)
                svg.line(x, 60 + k * size / 4, x + size, 60 + k * size / 4, stroke="#ffffffaa", sw=1.5)
            for cls, box in boxes:
                for shift, conf in ((0.0, 0.91), (0.035, 0.74), (-0.03, 0.52)):
                    x1, y1, x2, y2 = place((box[0] + shift, box[1] + shift / 2, box[2] + shift, box[3] + shift / 2),
                                           x, 60, size)
                    draw_box(svg, x1, y1, x2, y2, CLASS_COLORS[cls], None, dashed=conf < 0.9, sw=2)
            draw_box(svg, *place((0.75, 0.62, 0.9, 0.78), x, 60, size), "#64748b", "vest 0.08", dashed=True, sw=2)
        else:
            for cls, box in boxes:
                draw_box(svg, *place(box, x, 60, size), CLASS_COLORS[cls], f"{CLASS_NAMES[cls]} 0.91")
    svg.arrow(360, 200, 560, 200)
    svg.lines(460, 120, ["отбросить conf < 0.25", "оставить лучшую рамку", "среди перекрывающихся"], size=13, fill=MUTED)
    svg.text(490, 380, "Десятки кандидатов → по одной рамке на объект. Всё это — один прямой проход сети плюс постобработка.",
             size=15, weight=600)
    save("yolo_grid_nms.svg", svg)


def yolo_model_sizes() -> None:
    svg = Svg(980, 400, "Размеры моделей YOLO11: точность и скорость",
              "От n к x растут точность mAP50-95 и время инференса на CPU. Данные Ultralytics для COCO 640 px.")
    names = ["n", "s", "m", "l", "x"]
    maps = [39.5, 47.0, 51.5, 53.4, 54.7]
    speed = [56.1, 90.0, 183.2, 238.6, 462.8]
    params = [2.6, 9.4, 20.1, 25.3, 56.9]
    for chart, (title, values, maximum, color, unit) in enumerate(
            (("mAP50-95 на COCO", maps, 60, "#2563eb", ""), ("Время на CPU (ONNX), мс", speed, 500, "#dc2626", " мс"))):
        x, y, w, h = 80 + chart * 470, 70, 380, 220
        svg.text(x + w / 2, 45, title, size=17, weight=700)
        svg.line(x, y + h, x + w, y + h)
        for k, (name, value) in enumerate(zip(names, values)):
            bw = w / 5 - 18
            bx = x + k * w / 5 + 9
            bh = value / maximum * h
            svg.rect(bx, y + h - bh, bw, bh, fill=color, rx=4, opacity=0.85)
            svg.text(bx + bw / 2, y + h - bh - 8, f"{value:g}{unit}", size=13, weight=700)
            svg.text(bx + bw / 2, y + h + 22, f"yolo11{name}", size=13, fill=MUTED)
            if chart == 0:
                svg.text(bx + bw / 2, y + h + 40, f"{params[k]}M пар.", size=11, fill=MUTED)
    svg.text(490, 370, "Ориентиры для COCO 640 px из документации Ultralytics. На ваших данных и устройстве цифры будут другими.",
             size=14, fill=MUTED)
    save("yolo_model_sizes.svg", svg)


# ------------------------------------------------------------------ ult_01

def bbox_normalization() -> None:
    svg = Svg(980, 430, "Из пикселей в строку разметки YOLO",
              "Пиксельная рамка каски переводится в центр, ширину и высоту в долях от размеров кадра.")
    index, size = 0, 300
    svg.image(40, 70, size, size, scene_png(index))
    svg.rect(40, 70, size, size, stroke="#cbd5e1")
    cls, box = next(item for item in render_scene(index)[1] if item[0] == 0)
    x1, y1, x2, y2 = (round(value) for value in box)
    k = size / IMAGE_SIZE
    draw_box(svg, 40 + x1 * k, 70 + y1 * k, 40 + x2 * k, 70 + y2 * k, CLASS_COLORS[0], "helmet")
    svg.text(190, 50, f"Кадр {IMAGE_SIZE} × {IMAGE_SIZE} px", size=16, weight=700)
    svg.text(190, 398, f"x1={x1}, y1={y1}, x2={x2}, y2={y2} (пиксели)", size=15, weight=600, family=MONO)
    xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    rows = [("x_center", f"({x1} + {x2}) / 2 / {IMAGE_SIZE}", xc / IMAGE_SIZE),
            ("y_center", f"({y1} + {y2}) / 2 / {IMAGE_SIZE}", yc / IMAGE_SIZE),
            ("width", f"({x2} − {x1}) / {IMAGE_SIZE}", w / IMAGE_SIZE),
            ("height", f"({y2} − {y1}) / {IMAGE_SIZE}", h / IMAGE_SIZE)]
    svg.text(660, 60, "Формулы", size=17, weight=700)
    for row, (name, formula, value) in enumerate(rows):
        y = 100 + row * 58
        svg.rect(400, y - 26, 540, 44, fill="#fff", stroke="#cbd5e1", rx=8)
        svg.text(415, y + 2, name, size=15, weight=700, anchor="start", fill="#1e3a8a", family=MONO)
        svg.text(540, y + 2, f"= {formula}", size=15, anchor="start", family=MONO)
        svg.text(925, y + 2, f"= {value:.4f}", size=15, weight=700, anchor="end", family=MONO)
    line = f"0 {xc / IMAGE_SIZE:.4f} {yc / IMAGE_SIZE:.4f} {w / IMAGE_SIZE:.4f} {h / IMAGE_SIZE:.4f}"
    svg.rect(400, 340, 540, 50, fill="#0f172a", rx=8)
    svg.text(670, 372, line, size=18, weight=700, fill="#f8fafc", family=MONO)
    svg.text(670, 412, "class_id = 0, потому что names[0] = helmet", size=14, fill=MUTED)
    save("bbox_normalization.svg", svg)


def label_file_anatomy() -> None:
    svg = Svg(980, 330, "Строка файла разметки",
              "Пять чисел через пробел: ID класса, центр по X, центр по Y, ширина и высота в долях кадра.")
    parts = [("1", "ID класса", "names[1] = vest"), ("0.359", "x_center", "доля ширины"),
             ("0.402", "y_center", "доля высоты"), ("0.193", "width", "доля ширины"), ("0.223", "height", "доля высоты")]
    x = 110
    for value, name, note in parts:
        w = 60 if len(value) == 1 else 120
        svg.rect(x, 90, w, 60, fill="#0f172a", rx=8)
        svg.text(x + w / 2, 130, value, size=26, weight=700, fill="#f8fafc", family=MONO)
        svg.line(x + w / 2, 154, x + w / 2, 186, stroke=LINE)
        svg.text(x + w / 2, 208, name, size=15, weight=700, fill="#1e3a8a", family=MONO)
        svg.text(x + w / 2, 230, note, size=13, fill=MUTED)
        x += w + 40
    svg.text(490, 50, "train/labels/train_0.txt — по строке на каждый объект кадра", size=17, weight=700)
    svg.lines(490, 272, ["Все координаты от 0 до 1, поэтому разметка не зависит от разрешения кадра.",
                         "Кадр без объектов — пустой файл .txt (или его отсутствие): это тоже информация для модели."],
              size=14, fill=INK)
    save("label_file_anatomy.svg", svg)


# ------------------------------------------------------------------ ult_02

def transfer_learning() -> None:
    svg = Svg(980, 340, "Дообучение предобученной модели",
              "Признаки, выученные на большом наборе COCO, переиспользуются; голова детектора перестраивается под ваши классы.")
    ink = svg.panel(30, 60, 270, 210, "slate", "yolo11n.pt")
    svg.lines(165, 130, ["обучена на COCO:", "118 000 снимков,", "80 классов (person, car…)"], size=14, fill=MUTED)
    svg.text(165, 230, "стартовые веса", size=15, weight=700, fill=ink)
    svg.arrow(306, 165, 360, 165)
    ink = svg.panel(366, 60, 300, 210, "blue", "model.train(data=…)")
    svg.rect(386, 100, 170, 150, fill="#bfdbfe", rx=10)
    svg.lines(471, 150, ["backbone", "края, текстуры,", "формы — уже", "умеет"], size=13, fill="#1e3a8a")
    svg.rect(566, 100, 84, 150, fill="#fde68a", rx=10)
    svg.lines(608, 160, ["голова", "2 класса"], size=13, fill="#92400e")
    svg.arrow(672, 165, 726, 165)
    ink = svg.panel(732, 60, 220, 210, "green", "best.pt")
    svg.lines(842, 130, ["понимает helmet", "и vest на ваших", "кадрах"], size=14, fill=MUTED)
    svg.text(490, 300, "Нужно в разы меньше данных и эпох, чем при обучении со случайных весов.", size=15, weight=600)
    save("transfer_learning.svg", svg)


def training_log_anatomy() -> None:
    svg = Svg(920, 396, "Как читать журнал обучения",
              "Пример двух частей журнала. Обучение и валидация используют разные данные.")
    for y, title, names, values, meanings in [
        (38, "1. Обучение на train · пример эпохи",
         ["Epoch", "box_loss", "cls_loss", "dfl_loss", "Size"],
         ["3/3", "2.38", "2.06", "0.83", "64"],
         ["номер эпохи", "геометрия", "классы", "границы", "вход, px"]),
        (222, "2. Проверка на val · отдельный набор",
         ["Images", "P", "R", "mAP50", "mAP50-95"],
         ["12", "0.91", "0.30", "0.37", "0.20"],
         ["кадров", "точность", "полнота", "IoU 0.50", "IoU 0.50…0.95"]),
    ]:
        svg.text(460, y, title, size=21, weight=700)
        svg.rect(10, y + 18, 900, 120, fill="#0f172a", rx=10)
        for i, (name, value, meaning) in enumerate(zip(names, values, meanings)):
            x = 100 + i * 180
            svg.text(x, y + 52, name, size=19, weight=700, fill="#a5f3fc")
            svg.text(x, y + 86, value, size=22, weight=600, fill="#ffffff")
            svg.text(x, y + 118, meaning, size=17, fill="#cbd5e1")
    save("training_log_anatomy.svg", svg)


def loss_curves() -> None:
    svg = Svg(980, 340, "Здоровое обучение на графиках results.png",
              "Потери на train и val падают, метрика mAP50 растёт и выходит на плато.")
    epochs = list(range(0, 61))
    charts = [("box_loss", [(e, 1.6 * math.exp(-e / 15) + 0.45) for e in epochs],
               [(e, 1.7 * math.exp(-e / 15) + 0.55) for e in epochs], 2.3),
              ("cls_loss", [(e, 2.8 * math.exp(-e / 10) + 0.3) for e in epochs],
               [(e, 2.9 * math.exp(-e / 10) + 0.38) for e in epochs], 3.3),
              ("mAP50 (val)", [(e, 0.86 * (1 - math.exp(-e / 12))) for e in epochs], None, 1.0)]
    for index, (title, first, second, ymax) in enumerate(charts):
        x, y, w, h = 80 + index * 310, 60, 230, 190
        svg.text(x + w / 2, 42, title, size=16, weight=700)
        chart_axes(svg, x, y, w, h, "эпоха", "", xticks=[(0, "0"), (0.5, "30"), (1, "60")],
                   yticks=[(0.5, f"{ymax / 2:.1f}"), (1, f"{ymax:.1f}")])
        svg.path(polyline(first, x, y, w, h, 60, ymax), stroke="#2563eb", sw=3)
        if second:
            svg.path(polyline(second, x, y, w, h, 60, ymax), stroke="#dc2626", sw=3, dash="6 4")
    legend(svg, 340, 312, [("#2563eb", "train", False)])
    legend(svg, 470, 312, [("#dc2626", "val", True)])
    save("loss_curves.svg", svg)


# ------------------------------------------------------------------ ult_03

def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def iou_examples() -> None:
    svg = Svg(980, 380, "IoU: насколько совпадают рамки",
              "Площадь пересечения делится на площадь объединения. При пороге 0.5 первая пара считается совпадением.")
    gt = (0, 0, 120, 120)
    shifts = [(12, 8), (40, 36), (80, 70)]
    for index, (dx, dy) in enumerate(shifts):
        ox, oy = 90 + index * 300, 90
        pred = (dx, dy, dx + 120, dy + 120)
        value = _iou(gt, pred)
        ix1, iy1, ix2, iy2 = max(gt[0], pred[0]), max(gt[1], pred[1]), min(gt[2], pred[2]), min(gt[3], pred[3])
        svg.rect(ox + gt[0], oy + gt[1], 120, 120, fill="#dcfce7", stroke=GT_COLOR, sw=3)
        svg.rect(ox + pred[0], oy + pred[1], 120, 120, fill="#fee2e233", stroke=PRED_COLOR, sw=3, dash="7 4")
        if ix2 > ix1 and iy2 > iy1:
            svg.rect(ox + ix1, oy + iy1, ix2 - ix1, iy2 - iy1, fill="#f59e0b", opacity=0.55)
        verdict, color = (("порог пройден", "#166534") if value >= 0.5 else ("ниже порога", "#991b1b"))
        svg.text(ox + 100, 310, f"IoU = {value:.2f}", size=20, weight=800, fill=color)
        svg.text(ox + 100, 335, verdict, size=14, weight=600, fill=color)
    svg.text(490, 40, "IoU = площадь пересечения / площадь объединения · порог 0,5", size=18, weight=700)
    legend(svg, 340, 362, [(GT_COLOR, "разметка", False)])
    legend(svg, 480, 362, [(PRED_COLOR, "предсказание", True)])
    save("iou_examples.svg", svg)


def tp_fp_fn() -> None:
    svg = Svg(980, 420, "TP, FP и FN на одном кадре",
              "Зелёные рамки — разметка, красные пунктирные — предсказания. Из подсчёта следуют precision и recall.")
    index, size = 3, 330
    x, y = 40, 50
    svg.image(x, y, size, size, scene_png(index))
    svg.rect(x, y, size, size, stroke="#cbd5e1")
    boxes = scene_boxes(index)
    helmets = [box for cls, box in boxes if cls == 0]
    vests = [box for cls, box in boxes if cls == 1]
    for box in boxes:
        draw_box(svg, *place(box[1], x, y, size), GT_COLOR, None, sw=3)
    tp1 = helmets[0]
    draw_box(svg, *place((tp1[0] + 0.01, tp1[1] + 0.005, tp1[2] + 0.012, tp1[3] + 0.01), x, y, size),
             PRED_COLOR, "TP", dashed=True)
    tp2 = vests[1]
    draw_box(svg, *place((tp2[0] - 0.01, tp2[1], tp2[2] - 0.005, tp2[3] + 0.01), x, y, size), PRED_COLOR, "TP",
             dashed=True, label_below=True)
    draw_box(svg, *place((0.8, 0.12, 0.93, 0.25), x, y, size), PRED_COLOR, "FP", dashed=True)
    fn = vests[0]
    fx1, fy1, fx2, fy2 = place(fn, x, y, size)
    svg.rect(fx1 - 4, fy2 + 4, 34, 18, fill=GT_COLOR, rx=3)
    svg.text(fx1 + 13, fy2 + 18, "FN", size=12, weight=700, fill="#fff")
    hx1, hy1, hx2, hy2 = place(helmets[1], x, y, size)
    svg.rect(hx2 + 2, hy1 - 2, 34, 18, fill=GT_COLOR, rx=3)
    svg.text(hx2 + 19, hy1 + 12, "FN", size=12, weight=700, fill="#fff")
    rows = [("TP", "нашли правильно (IoU ≥ 0.5, тот же класс)", "2"), ("FP", "ложное срабатывание", "1"),
            ("FN", "объект пропущен (helmet справа, жилет слева)", "2")]
    svg.text(660, 70, "Подсчёт по кадру", size=18, weight=700)
    for row, (name, note, count) in enumerate(rows):
        ry = 100 + row * 54
        svg.rect(420, ry, 520, 44, fill="#fff", stroke="#cbd5e1", rx=8)
        svg.text(445, ry + 29, name, size=17, weight=800, anchor="start", fill="#1e3a8a")
        svg.text(490, ry + 28, note, size=14, anchor="start")
        svg.text(920, ry + 29, count, size=18, weight=800, anchor="end")
    svg.rect(420, 280, 520, 100, fill="#0f172a", rx=10)
    svg.text(680, 315, "precision = TP / (TP + FP) = 2 / 3 ≈ 0.67", size=17, weight=700, fill="#f8fafc", family=MONO)
    svg.text(680, 352, "recall    = TP / (TP + FN) = 2 / 4 = 0.50", size=17, weight=700, fill="#f8fafc", family=MONO)
    save("tp_fp_fn.svg", svg)


def pr_curve() -> None:
    svg = Svg(980, 430, "Кривая precision–recall и AP",
              "Предсказания сортируются по уверенности; при снижении порога растёт recall и обычно падает precision. Площадь под кривой — AP.")
    flags = [1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    confs = [0.95 - i * 0.047 for i in range(len(flags))]
    total = 10
    points, tp = [(0.0, 1.0)], 0
    for i, flag in enumerate(flags):
        tp += flag
        points.append((tp / total, tp / (i + 1)))
    envelope, best = [], 0.0
    for r, p in reversed(points):
        best = max(best, p)
        envelope.append((r, best))
    envelope.reverse()
    x, y, w, h = 110, 50, 480, 300
    chart_axes(svg, x, y, w, h, "recall", "precision",
               xticks=[(v, f"{v:.1f}") for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0)],
               yticks=[(v, f"{v:.1f}") for v in (0.2, 0.4, 0.6, 0.8, 1.0)])
    area, ap = [f"M{x} {y + h}"], 0.0
    previous_r = 0.0
    for r, p in envelope:
        ap += (r - previous_r) * p
        area.append(f"L{fmt(x + previous_r * w)} {fmt(y + h - p * h)}L{fmt(x + r * w)} {fmt(y + h - p * h)}")
        previous_r = r
    area.append(f"L{fmt(x + previous_r * w)} {y + h}Z")
    svg.path("".join(area), stroke="none", fill="#bfdbfe", opacity=0.7)
    svg.path(polyline(points, x, y, w, h, 1.0, 1.0), stroke="#2563eb", sw=3)
    for threshold in (0.8, 0.5, 0.25):
        k = max(i for i, c in enumerate(confs) if c >= threshold)
        r, p = points[k + 1]
        px, py = x + r * w, y + h - p * h
        svg.add(f'<circle cx="{fmt(px)}" cy="{fmt(py)}" r="6" fill="#dc2626"/>')
        svg.text(px + 10, py - 10, f"conf ≥ {threshold}", size=13, weight=700, fill="#991b1b", anchor="start")
    svg.text(x + w * 0.3, y + h - 40, f"AP ≈ {ap:.2f}", size=20, weight=800, fill="#1e3a8a")
    svg.lines(640, 90, ["Как построена кривая", "", "1. Все предсказания класса", "сортируют по уверенности.",
                        "2. Порог опускают сверху вниз;", "на каждом шаге считают P и R.",
                        "3. AP — площадь под кривой.", "4. mAP — среднее AP по классам.", "",
                        "mAP50: совпадение при IoU ≥ 0.5", "mAP50-95: среднее по порогам",
                        "IoU 0.50, 0.55, … 0.95"], size=14, anchor="start")
    save("pr_curve.svg", svg)


# ------------------------------------------------------------------ ult_04

CANDIDATES = [  # (class, dx, dy, dw, conf) relative to the annotated boxes of scene 3
    (0, 0.0, 0.0, 0.0, 0.88), (0, 0.02, 0.01, 0.01, 0.71), (0, -0.02, 0.0, 0.015, 0.43),
    (1, 0.0, 0.0, 0.0, 0.79), (1, 0.025, 0.02, 0.0, 0.62), (1, -0.015, -0.01, 0.01, 0.34),
]
JUNK = [((0.04, 0.6, 0.16, 0.74), 1, 0.12), ((0.82, 0.18, 0.95, 0.27), 0, 0.05), ((0.55, 0.55, 0.66, 0.66), 1, 0.03)]


def _candidate_boxes(index=3):
    boxes = scene_boxes(index)
    result = []
    for object_index, (cls, box) in enumerate(boxes):
        for c_cls, dx, dy, dw, conf in CANDIDATES:
            if c_cls != cls:
                continue
            factor = 1 - 0.18 * object_index
            result.append((cls, (box[0] + dx, box[1] + dy, box[2] + dx + dw, box[3] + dy), round(conf * factor, 2)))
    for box, cls, conf in JUNK:
        result.append((cls, box, conf))
    return result


def _nms(candidates, threshold=0.5):
    """The illustrated class-aware NMS suppresses IoU strictly above threshold."""
    kept = []
    for item in sorted(candidates, key=lambda value: -value[2]):
        if all(item[0] != other[0] or _iou(item[1], other[1]) <= threshold for other in kept):
            kept.append(item)
    return kept


def nms_before_after() -> None:
    svg = Svg(980, 448, "Как NMS подавляет дубли",
              "В этой сцене из 11 кандидатов остаются четыре рамки. Пунктиром отмечены семь удалённых дублей.")
    index, size = 3, 300
    candidates = [item for item in _candidate_boxes(index) if item[2] > 0.25]
    kept = _nms(candidates)
    for column, (title, items) in enumerate((("До NMS · conf > 0,25", candidates), ("После NMS · порог IoU 0,5", kept))):
        x = 70 + column * 540
        svg.text(x + size / 2, 40, title, size=18, weight=700)
        svg.image(x, 60, size, size, scene_png(index))
        svg.rect(x, 60, size, size, stroke="#cbd5e1")
        for item in items:
            cls, box, _ = item
            draw_box(svg, *place(box, x, 60, size), CLASS_COLORS[cls], dashed=item not in kept, sw=2)
        svg.text(x + size / 2, 390, f"рамок: {len(items)}", size=16, weight=700, fill=MUTED)
    svg.arrow(390, 210, 590, 210)
    svg.lines(490, 135, ["Начинаем с самой", "уверенной рамки.", "Сравниваем внутри класса."], size=14, fill=MUTED)
    svg.lines(490, 252, ["IoU > 0,5", "Убираем более слабую", "из двух рамок."], size=14, fill=MUTED)
    svg.text(490, 425, "Синие рамки — каски, розовые — жилеты. Пунктиром показаны отброшенные кандидаты.",
             size=15, fill=INK)
    save("nms_before_after.svg", svg)


def conf_thresholds() -> None:
    svg = Svg(980, 400, "Порог уверенности conf меняет вывод, а не модель",
              "Одни и те же предсказания при трёх порогах: низкий оставляет мусор, высокий теряет слабые верные объекты.")
    index, size = 3, 260
    candidates = _candidate_boxes(index)
    for column, threshold in enumerate((0.01, 0.25, 0.6)):
        x = 40 + column * 320
        items = _nms([item for item in candidates if item[2] > threshold])
        svg.text(x + size / 2, 40, f"conf = {threshold}", size=18, weight=700, family=MONO)
        svg.image(x, 60, size, size, scene_png(index))
        svg.rect(x, 60, size, size, stroke="#cbd5e1")
        for cls, box, conf in items:
            draw_box(svg, *place(box, x, 60, size), CLASS_COLORS[cls], f"{conf:.2f}", sw=2)
        note = ("3 лишние рамки", "4 верные рамки", "2 пропуска")[column]
        svg.text(x + size / 2, 350, f"рамок: {len(items)} · {note}", size=14, weight=600, fill=MUTED)
    svg.text(490, 385, "Синие рамки — каски, розовые — жилеты. Во всех трёх случаях порог IoU для NMS равен 0,5.", size=14, fill=INK)
    save("conf_thresholds.svg", svg)


# ------------------------------------------------------------------ ult_05

def export_pipeline() -> None:
    svg = Svg(980, 380, "Экспорт и проверка модели",
              "Веса PyTorch экспортируются в ONNX и запускаются в целевой среде; на каждом переходе есть что проверить.")
    blocks = [("best.pt", "PyTorch, Python", "blue"), ("model.export()", "format='onnx', imgsz, opset", "indigo"),
              ("best.onnx", "граф вычислений", "violet"), ("Runtime", "ONNX Runtime, OpenVINO…", "green")]
    for index, (title, note, color) in enumerate(blocks):
        x = 30 + index * 240
        ink = svg.panel(x, 70, 200, 100, color)
        svg.text(x + 100, 112, title, size=18, weight=700, fill=ink, family=MONO if "." in title else None)
        svg.text(x + 100, 142, note, size=12, fill=MUTED)
        if index < 3:
            svg.arrow(x + 204, 120, x + 236, 120)
    checks = [("Вход", "тот же imgsz, порядок каналов", "и нормализация, что при обучении"),
              ("Выход", "сравнить рамки и conf .pt и .onnx", "на одних и тех же кадрах"),
              ("Среда", "версия runtime поддерживает opset;", "замерить скорость на целевом устройстве")]
    for index, (title, first, second) in enumerate(checks):
        x = 60 + index * 300
        svg.rect(x, 210, 270, 110, fill="#fff", stroke="#cbd5e1", rx=12)
        svg.text(x + 135, 240, f"✓ {title}", size=16, weight=700, fill="#166534")
        svg.text(x + 135, 268, first, size=13)
        svg.text(x + 135, 290, second, size=13)
    svg.text(490, 40, "Экспорт — это не конец, а начало проверки в новой среде", size=17, weight=700)
    svg.text(490, 356, "Наличие .onnx ещё не доказывает, что модель работает так же: это нужно измерить.", size=14, fill=MUTED)
    save("export_pipeline.svg", svg)


def export_parity() -> None:
    svg = Svg(980, 330, "Сверка предсказаний .pt и .onnx",
              "Для каждого контрольного кадра сравнивают рамки и уверенность двух моделей и проверяют допуски.")
    header = ["кадр", "объект", "best.pt", "best.onnx", "IoU рамок", "Δ conf", "итог"]
    rows = [["val_0.jpg", "helmet", "0.912", "0.911", "0.998", "0.001", "✓"],
            ["val_0.jpg", "vest", "0.874", "0.873", "0.997", "0.001", "✓"],
            ["val_1.jpg", "helmet", "0.655", "0.602", "0.981", "0.053", "✗ проверить"]]
    widths = [130, 110, 120, 120, 130, 110, 150]
    y = 60
    x = 50
    for row_index, row in enumerate([header] + rows):
        cx = x
        for column, value in enumerate(row):
            fill = "#e2e8f0" if row_index == 0 else ("#fee2e2" if row[-1].startswith("✗") else "#fff")
            svg.rect(cx, y, widths[column], 44, fill=fill, stroke="#cbd5e1", sw=1)
            svg.text(cx + widths[column] / 2, y + 28, value, size=14, weight=700 if row_index == 0 else 400,
                     family=None if row_index == 0 or column in (0, 1, 6) else MONO)
            cx += widths[column]
        y += 44
    svg.lines(490, 270, ["Пример допусков: IoU рамок ≥ 0.99 и |Δ conf| ≤ 0.01 на всех контрольных кадрах.",
                         "Расхождение чаще всего означает разную предобработку или другой imgsz, а не «сломанный» экспорт."],
              size=14)
    save("export_parity.svg", svg)


# ------------------------------------------------------------------ SmarTrain block

def neural_input_shapes() -> None:
    svg = Svg(544, 448, "От RGB-кадра к пакету для PyTorch",
              "У одного кадра меняют порядок осей с HWC на CHW. Четыре таких кадра дают пакет BCHW.")
    rows = [
        ("Один кадр", "HWC", "высота, ширина, каналы", "128 × 128 × 3", "blue"),
        ("Тот же кадр", "CHW", "каналы, высота, ширина", "3 × 128 × 128", "violet"),
        ("Четыре кадра", "BCHW", "кадры, каналы, высота, ширина", "4 × 3 × 128 × 128", "green"),
    ]
    for i, (name, axes, labels, shape, color) in enumerate(rows):
        y = 8 + 154 * i
        ink = svg.panel(8, y, 528, 124, color)
        svg.text(272, y + 32, f"{name} · {axes}", size=23, weight=700, fill=ink)
        svg.text(272, y + 72, shape, size=32, weight=700, family=MONO)
        svg.text(272, y + 105, labels, size=21, fill=ink)
        if i < 2:
            svg.arrow(272, y + 126, 272, y + 148, sw=2)
    save("neural_input_shapes.svg", svg)


def workspace_writers() -> None:
    svg = Svg(544, 578, "Как команды используют рабочее пространство",
              "deploy создаёт пустой каталог models/. model release переносит туда выбранный запуск "
              "из runs/. Для учёта моделей есть отдельные команды реестра.")
    ink = svg.panel(8, 8, 528, 74, "slate")
    svg.text(272, 35, "smartrain deploy .", family=MONO, size=24, weight=700)
    svg.text(272, 68, "Создаёт каталоги. В models/ пока пусто.", size=21, fill=ink)
    for x, label in zip((86, 264, 452), ("Команда", "Читает", "Пишет"), strict=True):
        svg.text(x, 117, label, size=22, weight=700)
    steps = [
        ("scan", "raw_data/", "datasets/"),
        ("merge", "datasets/", "datasets/"),
        ("train", "datasets/", "runs/"),
        ("test", "runs/", "runs/"),
        ("analyze", "runs/", "analytics/"),
    ]
    for i, row in enumerate(steps):
        y = 127 + 38 * i
        if i % 2 == 0:
            svg.rect(8, y, 528, 38, fill="#e2e8f0", rx=8)
        for x, label, color in zip((86, 264, 452), row, (INK, "#1e3a8a", "#166534"), strict=True):
            svg.text(x, y + 26, label, size=22, family=MONO, fill=color, weight=600)
    ink = svg.panel(8, 330, 528, 123, "green")
    svg.text(272, 361, "smartrain model release --run …", family=MONO, size=22, weight=700, fill=ink)
    svg.text(272, 394, "Переносит весь каталог запуска", size=21)
    svg.text(147, 431, "runs/", size=27, weight=700, family=MONO, fill=ink)
    svg.arrow(207, 424, 337, 424)
    svg.text(414, 431, "models/", size=27, weight=700, family=MONO, fill=ink)
    ink = svg.panel(8, 467, 528, 103, "blue")
    svg.text(272, 495, "Реестр моделей в models/", size=23, weight=700, fill=ink)
    svg.text(272, 527, "registry models-add записывает модель", size=21)
    svg.text(272, 558, "registry models-list читает список", size=21)
    save("workspace_writers.svg", svg)


def scan_index() -> None:
    svg = Svg(980, 420, "Что делает scan",
              "Scan находит набор в raw_data, создаёт рабочую копию в datasets и записывает в datasets_info.json классы, структуру и число кадров.")
    svg.rect(30, 60, 300, 290, fill="#fff", stroke="#cbd5e1", rx=12)
    svg.text(180, 84, "вход", size=13, weight=700, fill=MUTED)
    tree = ["raw_data/", "└─ learn_demo/", "   ├─ data.yaml", "   ├─ train/images, labels", "   ├─ val/images, labels",
            "   └─ test/images, labels", "", "datasets/  (результат)", "├─ learn_demo/   копия", "│  └─ dataset_passport.json",
            "└─ datasets_info.json"]
    for row, value in enumerate(tree):
        svg.add(f'<text x="48" y="{110 + row * 22}" font-size="14" fill="{INK}" font-family="{MONO}" '
                f'xml:space="preserve">{esc(value)}</text>')
    svg.arrow(336, 205, 420, 205)
    svg.rect(345, 176, 66, 28, fill="#0f172a", rx=6)
    svg.text(378, 195, "scan", size=14, weight=700, fill="#f8fafc", family=MONO)
    svg.rect(430, 60, 520, 290, fill="#0f172a", rx=12)
    json_lines = ['"learn_demo": {', '  "classes": {"helmet": 0, "vest": 1},', '  "structure": "split",',
                  '  "elements_count": 36,', '  "data_path": "datasets/learn_demo",',
                  '  "source_ref": "raw_data/learn_demo",', '  "dataset_hash": "ef34b8e6",', '  "modified": false', "}"]
    for row, value in enumerate(json_lines):
        svg.add(f'<text x="452" y="{96 + row * 28}" font-size="15" fill="#e2e8f0" font-family="{MONO}" '
                f'xml:space="preserve">{esc(value)}</text>')
    svg.text(690, 340, "datasets/datasets_info.json", size=13, fill="#94a3b8")
    svg.text(490, 36, "Индекс — каталог наборов: где лежат, какие классы, сколько кадров", size=17, weight=700)
    svg.lines(490, 382, ["Ключ learn_demo потом передают в merge и train вместо пути к data.yaml.",
                         "После правки исходников повторите scan. Изменения того же размера могут сохранить dataset_hash."], size=14, fill=MUTED)
    save("scan_index.svg", svg)


def merge_remap() -> None:
    svg = Svg(980, 430, "Перенумерация классов при merge",
              "Два источника с разным порядком классов объединяются с фильтром helmet,vest; ID в строках разметки пересчитываются.")
    sources = [("Источник A", ["0: person", "1: helmet", "2: vest"], ["1 0.41 0.20 …", "2 0.40 0.45 …", "0 0.70 0.50 …"]),
               ("Источник B", ["0: vest", "1: helmet"], ["0 0.33 0.52 …", "1 0.31 0.24 …"])]
    for index, (title, names, rows) in enumerate(sources):
        y = 50 + index * 190
        svg.panel(30, y, 330, 170, "slate", title)
        svg.text(110, y + 60, "names", size=13, weight=700, fill=MUTED)
        svg.lines(110, y + 84, names, size=14, family=MONO)
        svg.text(265, y + 60, "строки .txt", size=13, weight=700, fill=MUTED)
        svg.lines(265, y + 84, rows, size=14, family=MONO)
        svg.arrow(366, y + 85, 450, 200)
    svg.rect(380, 176, 170, 36, fill="#0f172a", rx=8)
    svg.text(465, 199, "--classes helmet,vest", size=11, weight=700, fill="#f8fafc", family=MONO)
    svg.panel(560, 50, 390, 360, "green", "Объединённый набор")
    svg.text(650, 100, "names", size=13, weight=700, fill=MUTED)
    svg.lines(650, 124, ["0: helmet", "1: vest"], size=15, family=MONO)
    svg.text(840, 100, "пересчёт ID", size=13, weight=700, fill=MUTED)
    svg.lines(840, 124, ["A: 1 → 0", "A: 2 → 1", "A: 0 → удалён", "B: 0 → 1", "B: 1 → 0"], size=15, family=MONO)
    svg.lines(755, 285, ["Строки person отброшены фильтром.", "Порядок names задаёт новые ID;",
                         "проверяйте YAML и пару .txt вместе."], size=14, fill=INK)
    save("merge_remap.svg", svg)


def merge_resplit() -> None:
    svg = Svg(980, 360, "Merge заново делит кадры на части",
              "Кадры источника из train, val и test собираются вместе и распределяются по долям fusion-split: 80, 10 и 10 процентов.")
    parts = [("train", 4, "blue"), ("val", 4, "amber"), ("test", 4, "green")]
    svg.text(160, 50, "learn_demo (источник)", size=16, weight=700)
    for row, (name, count, color) in enumerate(parts):
        y = 70 + row * 76
        ink = svg.panel(40, y, 240, 62, color, rx=10)
        svg.text(90, y + 37, name, size=16, weight=700, fill=ink, family=MONO)
        for k in range(count):
            svg.rect(150 + k * 30, y + 18, 24, 26, fill=PALETTE[color][1], rx=4)
        svg.arrow(286, y + 31, 400, 180)
    svg.rect(406, 130, 170, 100, fill="#0f172a", rx=12)
    svg.lines(491, 166, ["merge", "--fusion-split", "0.8,0.1,0.1"], size=14, fill="#f8fafc", family=MONO)
    svg.text(820, 50, "merged_demo (результат)", size=16, weight=700)
    result = [("train", 10, "blue"), ("valid", 1, "amber"), ("test", 1, "green")]
    colors = ["blue", "amber", "green"]
    order = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]
    used = 0
    for row, (name, count, color) in enumerate(result):
        y = 70 + row * 76
        ink = svg.panel(660, y, 290, 62, color, rx=10)
        svg.text(705, y + 37, name, size=16, weight=700, fill=ink, family=MONO)
        for k in range(count):
            source = colors[order[used % len(order)]]
            used += 1
            svg.rect(760 + k * 18, y + 18, 14, 26, fill=PALETTE[source][1], rx=3)
        svg.arrow(582, 180, 654, y + 31)
    svg.lines(490, 310, ["Цвет квадрата — часть источника, откуда пришёл кадр: бывший test может попасть в train.",
                         "Чтобы сохранить исходный test нетронутым, используйте --exclude-test и оценивайте на нём отдельно."],
              size=14, fill=INK)
    save("merge_resplit.svg", svg)


def analyze_sources() -> None:
    svg = Svg(980, 340, "Откуда analyze берёт данные",
              "Сводная таблица собирается из файлов каталогов запусков: метаданных, истории эпох и метрик теста. Analyze ничего не обучает.")
    runs = ["run a", "run b", "run c"]
    files = [("training_metadata.json", "набор, параметры, система"), ("results.csv", "метрики по эпохам"),
             ("tests/test_metrics.csv", "итоговые метрики")]
    for index, name in enumerate(runs):
        y = 60 + index * 80
        svg.panel(30, y, 150, 60, "slate", rx=10)
        svg.text(105, y + 36, name, size=16, weight=700, family=MONO)
        svg.arrow(186, y + 30, 246, 160)
    for index, (name, note) in enumerate(files):
        y = 60 + index * 80
        svg.rect(250, y, 300, 60, fill="#fff", stroke="#a78bfa", rx=10)
        svg.text(400, y + 27, name, size=14, weight=700, fill="#5b21b6", family=MONO)
        svg.text(400, y + 47, note, size=13, fill=MUTED)
        svg.arrow(556, y + 30, 636, 160)
    svg.panel(642, 80, 310, 160, "green", "runs_summary.csv")
    svg.lines(797, 140, ["строка = запуск", "столбцы: набор, параметры,", "система, метрики"], size=14, fill=INK)
    svg.text(490, 312, "Нет метаданных — нет строки: прерванный запуск analyze не восстановит.", size=14, fill=MUTED)
    save("analyze_sources.svg", svg)


def smartrain_vs_ultralytics() -> None:
    svg = Svg(980, 360, "Что SmarTrain добавляет к model.train()",
              "Ядро обучения то же — Ultralytics. SmarTrain добавляет выбор данных, устройство, каталог запуска, метаданные и очередь.")
    svg.panel(330, 230, 320, 80, "blue")
    svg.text(490, 265, "Ultralytics model.train()", size=17, weight=700, fill="#1e3a8a")
    svg.text(490, 290, "эпохи, loss, веса, results.csv", size=13, fill=MUTED)
    layers = [("выбор набора из индекса", 70), ("профиль устройства и проверка CUDA", 70),
              ("каталог run с понятным именем", 360), ("training_metadata.json", 360),
              ("очередь запусков", 650), ("связь с analyze и registry", 650)]
    for index, (title, x) in enumerate(layers):
        y = 70 + (index % 2) * 70
        svg.rect(x, y, 260, 52, fill="#fff", stroke="#a78bfa", rx=10)
        svg.text(x + 130, y + 32, title, size=14, weight=600, fill="#5b21b6")
        svg.line(x + 130, y + 54, 490, 226, stroke="#c4b5fd", sw=1.5, dash="4 4")
    svg.text(490, 40, "smartrain train = те же веса + воспроизводимая обвязка", size=17, weight=700)
    svg.text(490, 340, "Через месяц по metadata можно ответить: на каких данных, с какими параметрами и где обучена модель.",
             size=14, fill=MUTED)
    save("smartrain_vs_ultralytics.svg", svg)


def analyze_table() -> None:
    svg = Svg(980, 360, "Сводная таблица запусков",
              "analyze export-table собирает параметры и метрики запусков в одну таблицу для сравнения.")
    header = ["run", "dataset", "epochs", "imgsz", "mAP50", "время"]
    rows = [["2026-12-01_train_a", "learn_demo v1", "30", "640", "0.712", "18 мин"],
            ["2026-12-02_train_b", "learn_demo v1", "30", "960", "0.748", "41 мин"],
            ["2026-12-03_train_c", "learn_demo v2", "30", "640", "0.801", "19 мин"]]
    widths = [210, 160, 90, 90, 110, 110]
    y = 60
    for row_index, row in enumerate([header] + rows):
        x = 105
        for column, value in enumerate(row):
            fill = "#e2e8f0" if row_index == 0 else "#fff"
            if row_index == 3 and column == 1:
                fill = "#fef3c7"
            svg.rect(x, y, widths[column], 42, fill=fill, stroke="#cbd5e1", sw=1)
            svg.text(x + widths[column] / 2, y + 27, value, size=14, weight=700 if row_index == 0 else 400,
                     family=MONO if row_index and column in (0, 4) else None)
            x += widths[column]
        y += 42
    svg.lines(490, 265, ["a и b сравнимы: тот же набор, отличается только imgsz → +0.036 mAP50 ценой ×2 времени.",
                         "c нельзя сравнивать с a «в лоб»: другая версия данных (жёлтая ячейка).",
                         "Таблица показывает разницу, но не объясняет причину — нужна гипотеза и повтор."], size=14)
    save("analyze_table.svg", svg)


def test_vs_train() -> None:
    svg = Svg(980, 330, "Обучение и тестирование — разные этапы",
              "Train использует train и val; test оценивает готовые веса на отложенном наборе и в нужных форматах.")
    svg.panel(40, 60, 400, 200, "blue", "smartrain train")
    svg.lines(240, 120, ["читает train и val", "меняет веса", "пишет run: веса, results.csv,", "training_metadata.json"],
              size=15)
    svg.panel(540, 60, 400, 200, "green", "smartrain test --formats pt")
    svg.lines(740, 120, ["читает готовые веса", "веса не меняет", "оценивает на test", "пишет tests/test_metrics.csv"],
              size=15)
    svg.arrow(446, 160, 534, 160)
    svg.text(490, 300, "Одинаковые числа в train и test не обязательны: test — независимый взгляд на модель.",
             size=14, fill=MUTED)
    save("test_vs_train.svg", svg)


def registry_flow() -> None:
    svg = Svg(980, 300, "Путь модели в реестр",
              "После теста модель с метриками и происхождением записывается в реестр, откуда её выбирают для развёртывания.")
    steps = [("run", "веса + metadata", "slate"), ("test", "метрики на test", "blue"),
             ("registry", "запись: метрики, данные, формат", "violet"), ("выбор", "лучшая по критериям задачи", "green")]
    for index, (title, note, color) in enumerate(steps):
        x = 30 + index * 240
        ink = svg.panel(x, 80, 200, 110, color)
        svg.text(x + 100, 126, title, size=19, weight=700, fill=ink, family=MONO)
        svg.text(x + 100, 158, note, size=13, fill=MUTED)
        if index < 3:
            svg.arrow(x + 204, 135, x + 236, 135)
    svg.text(490, 46, "Реестр отвечает на вопрос «какая модель лучше и почему» данными, а не памятью", size=16, weight=700)
    svg.text(490, 250, "Модель без записи о данных и метриках нельзя честно сравнить с другими.", size=14, fill=MUTED)
    save("registry_flow.svg", svg)


# ------------------------------------------------------------------ labs and capstone

def augmentations() -> None:
    svg = Svg(980, 500, "Аугментации одного кадра",
              "Отражение, яркость, поворот, масштаб и мозаика создают новые обучающие примеры; рамки преобразуются вместе с картинкой.")
    size = 180
    index = 0
    variants = ["исходный", "отражение", "темнее", "поворот 8°", "масштаб ×1.3", "мозаика"]
    for k, title in enumerate(variants):
        x, y = 40 + (k % 3) * 310, 60 + (k // 3) * 210
        svg.text(x + size / 2 + 50, y - 10, title, size=15, weight=700)
        ox = x + 50
        clip = svg.clip(ox, y, size, size)
        body: list[str] = []
        sub = Svg(1, 1, "", "")
        if k == 5:
            for tile, scene in enumerate((0, 1, 2, 3)):
                tx, ty = ox + (tile % 2) * size / 2, y + (tile // 2) * size / 2
                sub.image(tx, ty, size / 2, size / 2, scene_png(scene))
                for cls, box in scene_boxes(scene):
                    draw_box(sub, *place(box, tx, ty, size / 2), CLASS_COLORS[cls], None, sw=2)
        else:
            brightness = 0.6 if k == 2 else 1.0
            sub.image(ox, y, size, size, scene_png(index, brightness=brightness))
            for cls, box in scene_boxes(index):
                draw_box(sub, *place(box, ox, y, size), CLASS_COLORS[cls], None, sw=2.5)
        body = sub.parts
        transform = ""
        cx, cy = ox + size / 2, y + size / 2
        if k == 1:
            transform = f"translate({fmt(2 * cx)} 0) scale(-1 1)"
        elif k == 3:
            transform = f"rotate(8 {fmt(cx)} {fmt(cy)})"
        elif k == 4:
            transform = f"translate({fmt(cx)} {fmt(cy)}) scale(1.3) translate({fmt(-cx)} {fmt(-cy)})"
        svg.add(f'<g clip-path="url(#{clip})"><g transform="{transform}">' + "".join(body) + "</g></g>")
        svg.rect(ox, y, size, size, stroke="#cbd5e1")
    svg.text(490, 484, "Аугментации применяются к train «на лету»; val и test оставляют как есть, чтобы оценка была честной.",
             size=14, fill=MUTED)
    save("augmentations.svg", svg)


def class_balance() -> None:
    svg = Svg(980, 360, "Баланс классов до и после",
              "До балансировки жилетов в шесть раз меньше, чем касок; после дублирования и аугментации редкого класса перекос уменьшается.")
    data = [("до", 900, 150), ("после balance", 900, 600)]
    for column, (title, helmet, vest) in enumerate(data):
        x, y, h = 120 + column * 420, 70, 200
        svg.text(x + 130, 50, title, size=17, weight=700)
        svg.line(x, y + h, x + 260, y + h)
        for k, (name, value, color) in enumerate((("helmet", helmet, CLASS_COLORS[0]), ("vest", vest, CLASS_COLORS[1]))):
            bh = value / 1000 * h
            bx = x + 30 + k * 120
            svg.rect(bx, y + h - bh, 80, bh, fill=color, rx=4, opacity=0.85)
            svg.text(bx + 40, y + h - bh - 8, str(value), size=14, weight=700)
            svg.text(bx + 40, y + h + 22, name, size=14, fill=MUTED, family=MONO)
    svg.text(490, 330, "Балансируют только train. Новые копии редкого класса должны отличаться — иначе модель их просто запомнит.",
             size=14, fill=INK)
    save("class_balance.svg", svg)


def imgsz_detail() -> None:
    svg = Svg(980, 360, "Что модель видит при разном imgsz",
              "Один и тот же кадр, уменьшенный до 32, 64 и 128 пикселей: на малом размере каска превращается в пару пикселей.")
    for column, size in enumerate((32, 64, 128)):
        x = 60 + column * 310
        svg.text(x + 120, 40, f"imgsz = {size}", size=18, weight=700, family=MONO)
        svg.image(x, 60, 240, 240, scene_png(1, size=240, downsample=size))
        svg.rect(x, 60, 240, 240, stroke="#cbd5e1")
    svg.text(490, 336, "Больше imgsz — больше деталей, но вычисления растут примерно квадратично: 2× сторона ≈ 4× работы.",
             size=14, fill=INK)
    save("imgsz_detail.svg", svg)


def experiment_design() -> None:
    svg = Svg(980, 360, "План честного эксперимента",
              "Два запуска отличаются ровно одним параметром; всё остальное зафиксировано, результаты записываются в таблицу.")
    header = ["", "knob_a", "knob_b"]
    rows = [["данные", "dataset v1", "dataset v1"], ["модель", "learn.pt", "learn.pt"], ["epochs / batch", "3 / 4", "3 / 4"],
            ["imgsz", "64", "96"], ["время, с", "запишите", "запишите"], ["mAP50", "запишите", "запишите"]]
    widths = [200, 220, 220]
    y = 50
    for row_index, row in enumerate([header] + rows):
        x = 170
        for column, value in enumerate(row):
            fill = "#e2e8f0" if row_index == 0 else "#fff"
            if row_index == 4 and column:
                fill = "#fef3c7"
            svg.rect(x, y, widths[column], 38, fill=fill, stroke="#cbd5e1", sw=1)
            svg.text(x + widths[column] / 2, y + 25, value, size=14, weight=700 if row_index == 0 or column == 0 else 400)
            x += widths[column]
        y += 38
    svg.text(490, 330, "Короткий опыт на CPU. Меняем только размер входа и проверяем разброс при повторах.", size=14)
    save("experiment_design.svg", svg)


def capstone_pipeline() -> None:
    svg = Svg(880, 400, "Два режима итоговой программы",
              "Полный запуск обучает модель. Отладка получает её копию. Анализ использует одни и те же веса.")
    for x, mode, action, source in [(225, "full · обучение", "START_WEIGHTS → train", "свой best.pt"),
                                    (655, "analyze · отладка", "Копия весов этого запуска", "inputs/best.pt")]:
        svg.rect(x-196, 16, 392, 122, fill="#ecfdf5", stroke="#047857", rx=12)
        svg.text(x, 49, mode, size=22, weight=700)
        svg.text(x, 83, action, size=19)
        svg.text(x, 116, source, size=19)
        svg.arrow(x, 139, x, 178)
    for y, title in [(182, "Загрузить CHECKPOINT"), (263, "val → метрики      ·      predict на test → рамки"),
                     (344, "analysis.json каждого режима и общий README")]:
        svg.rect(40, y, 800, 50, fill="#eff6ff", stroke="#475569", rx=10)
        svg.text(440, y+32, title, size=21, weight=700)
        if y < 344:
            svg.arrow(440, y+51, 440, y+78)
    save("capstone_pipeline.svg", svg)


def report_checklist() -> None:
    svg = Svg(980, 360, "Чек-лист README итогового проекта",
              "README отвечает на пять вопросов: цель проекта, данные и разметка, параметры обучения, результаты и ограничения.")
    items = [("Цель проекта", "задача, пользователь результата, критерий успеха"),
             ("Данные и разметка", "источник, кадры по частям, классы и их порядок, формат"),
             ("Параметры обучения", "стартовые веса, imgsz, epochs, batch, устройство, команда"),
             ("Результаты", "последняя эпоха в CSV и отдельная оценка best.pt на val"),
             ("Ограничения", "чего результат не доказывает и какие проверки нужны дальше")]
    for index, (title, note) in enumerate(items):
        y = 64 + index * 54
        svg.rect(80, y, 820, 44, fill="#fff", stroke="#cbd5e1", rx=8)
        svg.text(110, y + 28, "☐", size=20, anchor="start", fill="#166534")
        svg.text(145, y + 28, title, size=16, weight=700, anchor="start")
        svg.text(360, y + 28, note, size=14, anchor="start", fill=MUTED)
    svg.text(490, 36, "Хороший отчёт позволяет другому человеку повторить работу", size=17, weight=700)
    svg.text(490, 346, "Сверьте args.yaml, results.csv и анализ одних весов в обоих режимах.", size=14, fill=MUTED)
    save("report_checklist.svg", svg)


FIGURES = [
    pixels_matrix, neural_input_shapes, convolution_filter, image_axes, feature_hierarchy, helmet_resolution, training_loop, learning_rate_steps, train_val_curves,
    data_splits, scene_three_tasks, semantic_vs_instance, yolo_grid_nms, yolo_model_sizes, bbox_normalization,
    label_file_anatomy, transfer_learning, training_log_anatomy, loss_curves, iou_examples, tp_fp_fn, pr_curve,
    nms_before_after, conf_thresholds, export_pipeline, export_parity, workspace_writers, scan_index, merge_remap,
    smartrain_vs_ultralytics, analyze_table, merge_resplit, analyze_sources, test_vs_train, registry_flow, augmentations, class_balance, imgsz_detail,
    experiment_design, capstone_pipeline, report_checklist,
]


def main() -> None:
    for figure in FIGURES:
        figure()
    print(f"generated {len(FIGURES)} illustrations in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
