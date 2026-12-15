"""Reset a single Learn root after installation, while no service owns it."""
from __future__ import annotations

import argparse
from pathlib import Path

from smartrain.services.learn.state_lock import StateLock
from smartrain.services.learn.workspace import LearningWorkspace


def reset_after_install(root: Path) -> None:
    state = root / ".smartrain-learn"
    if not (state / "progress.json").is_file():
        return
    with StateLock(state / "service.lock", timeout=0):
        result = LearningWorkspace(root).reset_progress()
        print("Резервная копия прогресса сохранена в", result["backup"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--confirm", action="store_true", required=True)
    reset_after_install(parser.parse_args().root.resolve())
