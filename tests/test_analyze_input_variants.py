"""Analysis inputs encountered in YAML profiles, mixed CSV columns and prediction streams."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartrain.core.runtime.run_artifacts import preferred_run_model_path
from smartrain.services.analyze import cli_commands
from smartrain.services.analyze.report_writer import write_analysis_report


@pytest.mark.parametrize(("imgsz", "expected"), [("480", 480), ("[512, 640]", 512), ("[]", 640)])
def test_val_profile_keeps_half_setting_with_scalar_or_list_size(tmp_path: Path, imgsz: str, expected: int) -> None:
    config = tmp_path / "train-ultralytics" / "args.yaml"
    config.parent.mkdir()
    config.write_text(f"batch: 2\nimgsz: {imgsz}\nhalf: false\n", encoding="utf-8")
    assert cli_commands._resolve_run_val_profile(str(tmp_path)) == (2, expected, False)


def test_report_converts_valid_latencies_in_mixed_csv_columns(tmp_path: Path) -> None:
    perf = tmp_path / "format_performance_compare_test.csv"
    perf.write_text(
        "run_name,format,perf_inference_ms_per_frame,perf_total_ms_per_frame\n"
        "run_a,pt,8,16\n"
        "run_a,onnx,unavailable,missing\n",
        encoding="utf-8",
    )
    manifest = {
        "session_name": "mixed",
        "profile": "speed",
        "baseline": "run_a",
        "others": [],
        "tables": [],
        "images": [],
        "artifacts": [],
        "format_comparison": {"perf_test_csv": perf.name},
        "abbreviations": {},
    }
    write_analysis_report(str(tmp_path), manifest, no_pdf=True, no_odt=True)
    report = (tmp_path / "en" / "index.md").read_text(encoding="utf-8")
    assert "Read error" not in report
    assert "| 8 | 125 |" in report
    assert "| 16 | 62.5 |" in report
    assert "| missing | no data |" in report


def test_benchmark_consumes_lazy_predictions_for_warmup_and_timing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    weights = Path(preferred_run_model_path(str(runs / "run_a")))
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    data = tmp_path / "data.yaml"
    data.write_text("test: images\n", encoding="utf-8")
    image = tmp_path / "images" / "one.jpg"
    image.parent.mkdir()
    image.write_bytes(b"frame")
    output = tmp_path / "results.csv"
    seen: list[Path] = []

    def predict(*, source: str, **kwargs: object) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(speed={"inference": 20.0})
        seen.append(Path(source))

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: SimpleNamespace(predict=predict)))
    monkeypatch.setattr(cli_commands, "_clear_gpu_memory", lambda: None)
    cli_commands.cmd_inference_benchmark(
        argparse.Namespace(
            runs_group_dir=str(runs),
            data_yaml=str(data),
            frames=1,
            device="cpu",
            half=False,
            workspace=str(tmp_path),
            out_csv=str(output),
        )
    )
    assert seen == [image, image]
    with output.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["avg_inference_ms_per_frame"]) == 20
    assert float(row["avg_inference_fps"]) == 50
