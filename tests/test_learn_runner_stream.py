from __future__ import annotations

import sys
import time

from smartrain.services.learn.runner import run_command


def test_run_command_streams_output_before_process_finishes(tmp_path) -> None:
    chunks: list[tuple[str, str]] = []
    started = time.monotonic()
    arrived = []
    result = run_command(
        [sys.executable, "-c", "import time; print('phase one'); time.sleep(1); print('phase two')"],
        cwd=tmp_path,
        timeout_sec=5,
        output_callback=lambda stream, text: (arrived.append(time.monotonic()-started), chunks.append((stream, text))),
    )

    assert result["ok"] is True
    assert "phase one" in result["stdout"]
    assert "phase two" in result["stdout"]
    assert chunks
    assert chunks[0][0] == "stdout"
    assert "phase one" in "".join(text for _, text in chunks)

    assert arrived[0] < 0.9, "first print must arrive while child is still sleeping"
