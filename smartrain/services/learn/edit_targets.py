"""Stable course markers and explicit editable JSON fields."""

from __future__ import annotations

import re

MARKER = re.compile(r"(?:#|//|<!--)\s*learn-edit:([a-zA-Z0-9_-]+)")


def edit_targets(content: str, *, fields=(), label_class: int | None = None) -> list[dict]:
    lines = content.split("\n")
    targets = []
    for index, line in enumerate(lines):
        match = MARKER.search(line)
        if match:
            target = index
            if line.lstrip().startswith(("#", "//", "<!--")):
                target = next((i for i in range(index + 1, len(lines)) if lines[i].strip()
                               and not lines[i].lstrip().startswith(("#", "//", "<!--"))), index)
            targets.append({"id": match[1], "line": target + 1, "kind": "marker"})
        for field in fields:
            if re.match(r'\s*"' + re.escape(field) + r'"\s*:', line):
                targets.append({"id": field, "line": index + 1, "kind": "field"})
    if label_class is not None:
        label_line = next((i + 1 for i, row in enumerate(lines) if row.strip().startswith(f"{label_class} ")),
                    len(lines))
        targets.append({"id": "yolo-label", "line": label_line, "kind": "label", "class_id": label_class})
    return targets
