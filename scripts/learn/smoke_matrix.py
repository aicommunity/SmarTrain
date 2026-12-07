#!/usr/bin/env python3
"""Local/remote smoke orchestrator for SmarTrain learn."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd, env=env)


def local_windows(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SMART_TRAIN_LEARN_DEVICE"] = "cpu"
    env["PYTHONUTF8"] = "1"
    doctor = out / "doctor-cpu.json"
    with doctor.open("w", encoding="utf-8") as fh:
        subprocess.check_call([sys.executable, "-m", "smartrain", "learn", "doctor", "--json"], stdout=fh, env=env)
    run([sys.executable, "-m", "pytest", "-m", "learn and not learn_gpu and not learn_slow", "-q"], env=env)
    run([sys.executable, "-m", "smartrain", "learn", "start", "ult_01_dataset"], env=env)
    run([sys.executable, "-m", "smartrain", "learn", "check", "--device", "cpu"], env=env)
    # GPU optional
    try:
        import torch

        if torch.cuda.is_available():
            env2 = env.copy()
            env2["SMART_TRAIN_LEARN_DEVICE"] = "0"
            env2["SMART_TRAIN_LEARN_RUN_GPU_TESTS"] = "1"
            run([sys.executable, "-m", "pytest", "-m", "learn_gpu", "-q"], env=env2)
        else:
            (out / "SKIPPED_NO_CUDA").write_text("no cuda\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        (out / "SKIPPED_NO_CUDA").write_text(str(exc), encoding="utf-8")


def remote_linux(host: str, out: Path) -> None:
    script = Path(__file__).with_name("remote_linux_smoke.sh")
    out.mkdir(parents=True, exist_ok=True)
    run(["bash", str(script), host, str(out)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local-windows", action="store_true")
    p.add_argument("--remote-linux", default=None, help="user@host")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or f"verification-artifacts/learn-smoke-{stamp}")
    if args.local_windows:
        local_windows(out / "windows")
    if args.remote_linux:
        remote_linux(args.remote_linux, out / "linux")
    if not args.local_windows and not args.remote_linux:
        p.error("specify --local-windows and/or --remote-linux")
    print(json.dumps({"out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
