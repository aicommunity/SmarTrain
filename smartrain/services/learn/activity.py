"""Opt-in local activity journal for learn pilots."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


_ALLOWED = {
    "session_start": {"track"},
    "route_changed": {"track"},
    "screen_opened": {"track", "screen", "unit_id"},
    "hint_used": {"track", "unit_id", "hint_index"},
    "check_result": {"track", "unit_id", "task_id", "level", "passed"},
    "run_result": {"track", "unit_id", "screen", "outcome"},
}


class ActivityJournal:
    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def count(self) -> int:
        if not self.path.is_file():
            return 0
        return sum(1 for _ in self.path.open(encoding="utf-8"))

    def summary(self) -> dict[str, Any]:
        return {"event_count": self.count()}

    def export(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


def make_event(event: str, session_id: str, **fields: Any) -> dict[str, Any]:
    allowed = _ALLOWED.get(event)
    if allowed is None or set(fields) - allowed:
        raise ValueError(f"invalid activity event {event}")
    row = {"timestamp": time.time(), "session_id": session_id, "event": event}
    row.update(fields)
    return row
