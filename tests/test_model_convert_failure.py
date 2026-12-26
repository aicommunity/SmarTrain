import sys
from pathlib import Path

import pytest

from smartrain.services.models import model_convert_service as convert


@pytest.mark.parametrize("target", ["onnx", "tensorrt-engine", "tensorrt-trt"])
def test_missing_ultralytics_counts_one_failed_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    source = tmp_path / "model.pt"
    source.touch()
    args = convert.build_model_convert_arg_parser().parse_args(["--format", target, "--imgsz", "640"])
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setattr(convert, "_check_tensorrt_ready", lambda: (True, "ready"))
    monkeypatch.setattr(convert, "_check_trtexec_gpu_ready", lambda: (True, "ready"))

    assert convert._convert_one(source, args) == (False, True, False, 0, 1, 0)
