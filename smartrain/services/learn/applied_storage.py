"""Training folders of the applied lessons: temporary photo copies, checkpoints and their use."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .applied_data import read, safe
from .safe_paths import is_link_or_junction

_RUN = re.compile(r"[0-9a-f]{12}")


def training_runs(ws) -> list[Path]:
    root = safe(ws.state_dir, "exp")
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if _RUN.fullmatch(p.name) and p.is_dir() and not is_link_or_junction(p))


def discard_copies(ws) -> None:
    """Remove photo copies left by finished, failed or stopped training. Hold the job lease.

    Only a finished training has source.json. Locked files stay until the next call.
    """
    for run in training_runs(ws):
        shutil.rmtree(run / "data" if (run / "source.json").is_file() else run, ignore_errors=True)


def unused_runs(ws) -> list[Path]:
    """Runs whose weights support no saved report. An unreadable receipt stops the search."""
    used: set[str] = set()
    receipts = safe(ws.state_dir, "applied")
    for path in receipts.glob("*.json"):
        weights = read(receipts, path.name).get("weights")
        if isinstance(weights, dict):
            used.update(Path(rel).parts[1] for rel in weights)
    return [run for run in training_runs(ws) if run.name not in used]
