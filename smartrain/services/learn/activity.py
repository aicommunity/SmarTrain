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
    "attempt_activated": {"track", "unit_id", "attempt_id"},
    # Pilot timing (K7): when a lesson was opened and how long each job kept the learner waiting.
    "unit_opened": {"track", "unit_id"},
    "job_finished": {"track", "unit_id", "kind", "phase", "device", "seconds", "state"},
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


# ---------------------------------------------------------------- pilot report (K7)

def device_class(device: str | int | None) -> str:
    name = str(device if device is not None else "").strip().lower()
    if name.startswith("cuda") or name.isdigit():
        return "cuda"
    return "cpu" if name == "cpu" else "unknown"


def learner_unit_times(rows: list[dict[str, Any]], *, idle_cap_seconds: float = 1200.0) -> dict[str, dict[str, Any]]:
    """Per lesson for one learner: time with the lesson open, time spent waiting for jobs, checks and hints.

    A lesson is "open" from its unit_opened event until the next unit_opened or the session's last
    event. The journal has no keystrokes, so long pauses cannot be told from reading: each gap
    between events counts at most ``idle_cap_seconds``. The result is an estimate to set next to
    the teacher's own observation, not a stopwatch.
    """
    units: dict[str, dict[str, Any]] = {}

    def entry(unit_id: str) -> dict[str, Any]:
        return units.setdefault(unit_id, {"open_seconds": 0.0, "wait_seconds": 0.0, "checks": 0,
                                          "checks_passed": 0, "hints": 0, "devices": set(), "incomplete": False})

    sessions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if isinstance(row.get("timestamp"), (int, float)):
            sessions.setdefault(str(row.get("session_id")), []).append(row)
    for events in sessions.values():
        events.sort(key=lambda row: row["timestamp"])
        current: str | None = None
        previous: float | None = None
        opened_at = None
        for row in events:
            now = float(row["timestamp"])
            if current is not None and previous is not None:
                entry(current)["open_seconds"] += min(max(0.0, now - previous), idle_cap_seconds)
            previous = now
            event, unit_id = row.get("event"), row.get("unit_id")
            if event == "unit_opened" and unit_id:
                if current is not None and opened_at == now:
                    entry(current)["incomplete"] = True
                current = str(unit_id)
                opened_at = now
                entry(current)
                continue
            if unit_id and str(unit_id) != current:
                # A CLI command in another session cannot close the reading interval.
                entry(str(unit_id))["incomplete"] = True
            if event == "job_finished" and unit_id:
                item = entry(str(unit_id))
                elapsed = row.get("seconds")
                if not isinstance(elapsed, (int, float)) or not 0 <= elapsed < float("inf"):
                    item["incomplete"] = True
                    elapsed = 0.0
                item["wait_seconds"] += elapsed
                if opened_at is None or elapsed > now - opened_at + 0.1:
                    item["incomplete"] = True
                if row.get("kind") in {"run", "check", "experiment"}:
                    item["devices"].add(device_class(row.get("device")))
            elif event == "check_result" and unit_id:
                item = entry(str(unit_id))
                item["checks"] += 1
                item["checks_passed"] += int(bool(row.get("passed")))
            elif event == "hint_used" and unit_id:
                entry(str(unit_id))["hints"] += 1
        if current is not None and previous == opened_at:
            entry(current)["incomplete"] = True
    for item in units.values():
        if item["open_seconds"] <= 0 or item["wait_seconds"] > item["open_seconds"] + 0.1:
            item["incomplete"] = True
        item["active_seconds"] = max(0.0, item["open_seconds"] - item["wait_seconds"])
        if "unknown" in item["devices"]:
            item["incomplete"] = True
        devices = item["devices"] - {"unknown"}
        item["device"] = "mixed" if len(devices) > 1 else next(iter(devices), "none")
        del item["devices"]
    return units


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def pilot_report(learners: list[list[dict[str, Any]]], catalog: dict[str, dict[str, Any]],
                 *, idle_cap_seconds: float = 1200.0) -> dict[str, Any]:
    """Medians across learners for each lesson and device class, next to the catalog estimate."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rows in learners:
        for unit_id, item in learner_unit_times(rows, idle_cap_seconds=idle_cap_seconds).items():
            groups.setdefault((unit_id, item["device"]), []).append(item)
    order = {unit_id: index for index, unit_id in enumerate(catalog)}
    lessons = []
    for (unit_id, device), items in sorted(groups.items(), key=lambda pair: (order.get(pair[0][0], 10**6), pair[0][1])):
        eligible = [item for item in items if not item["incomplete"] and device in ("cpu", "cuda")]
        total = _median([item["open_seconds"] / 60 for item in items])
        lessons.append({
            "unit_id": unit_id,
            "title": (catalog.get(unit_id) or {}).get("title", unit_id),
            "device": device,
            "learners": len(items),
            "incomplete_learners": sum(item["incomplete"] for item in items),
            "eligible_learners": len(eligible),
            "median_minutes": round(total, 1),
            "median_active_minutes": round(_median([item["active_seconds"] / 60 for item in items]), 1),
            "median_wait_minutes": round(_median([item["wait_seconds"] / 60 for item in items]), 1),
            "checks_per_learner": round(sum(item["checks"] for item in items) / len(items), 1),
            "hints_per_learner": round(sum(item["hints"] for item in items) / len(items), 1),
            "catalog_minutes": (catalog.get(unit_id) or {}).get("duration_minutes"),
            # Round to 5 minutes, as the catalog does; too few learners give no suggestion.
            "suggested_minutes": (int(max(5, round(_median([i["open_seconds"] for i in eligible]) / 300) * 5))
                                  if len(eligible) >= 3 else None),
        })
    return {"learners": len(learners), "idle_cap_minutes": round(idle_cap_seconds / 60, 1), "lessons": lessons}
