"""Draw the SmarTrain Windows icon without importing the application package."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw


def draw(size: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    margin = max(1, size // 16)
    draw.rounded_rectangle((margin, margin, size - margin - 1, size - margin - 1),
                           radius=size // 5, fill=(19, 52, 79, 255), outline=(81, 163, 209, 255),
                           width=max(1, size // 32))
    # Three connected feature nodes form a simple vision/network mark at every icon size.
    points = [(size * .31, size * .34), (size * .68, size * .28),
              (size * .50, size * .63), (size * .30, size * .76), (size * .72, size * .72)]
    connections = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4)]
    width = max(1, size // 22)
    for left, right in connections:
        draw.line((*points[left], *points[right]), fill=(119, 190, 226, 255), width=width)
    radius = max(2, size // 12)
    colors = [(255, 195, 79, 255), (91, 207, 176, 255), (101, 175, 235, 255),
              (91, 207, 176, 255), (255, 195, 79, 255)]
    for (x, y), color in zip(points, colors):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color,
                     outline=(242, 248, 252, 255), width=max(1, size // 48))
    return image


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    output = Path(argv[0] if argv else "smartrain.ico")
    output.parent.mkdir(parents=True, exist_ok=True)
    draw(256).save(output, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
    print(f"Значок -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
