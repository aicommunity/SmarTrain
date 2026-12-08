from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "installer" / "build"))

import runtime_validation  # noqa: E402


def test_validation_uses_temporary_ultralytics_config_not_inherited_user_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    user_config = tmp_path / "user-ultralytics"
    user_config.mkdir()
    sentinel = user_config / "settings.json"
    sentinel.write_text('{"sync": true, "clearml": true}', encoding="utf-8")
    lock = tmp_path / "requirements.lock"
    lock.write_text("", encoding="utf-8")
    manifest = tmp_path / "runtime-manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    output = tmp_path / "report.json"
    seen: dict[str, str | None] = {}

    def fake_validate(*_args):
        seen["config_dir"] = os.environ.get("YOLO_CONFIG_DIR")
        seen["autoinstall"] = os.environ.get("YOLO_AUTOINSTALL")
        return {"ok": True, "status": "passed", "checks": []}

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(user_config))
    monkeypatch.setenv("YOLO_AUTOINSTALL", "True")
    monkeypatch.setattr(runtime_validation, "validate", fake_validate)

    result = runtime_validation.main([
        "--profile", "cpu", "--lock", str(lock), "--manifest", str(manifest), "--output", str(output)
    ])

    assert result == 0
    assert seen["config_dir"] != str(user_config)
    assert seen["config_dir"] and Path(seen["config_dir"]).name.startswith("smartrain-ultralytics-validation-")
    assert seen["autoinstall"] == "False"
    assert os.environ["YOLO_CONFIG_DIR"] == str(user_config)
    assert os.environ["YOLO_AUTOINSTALL"] == "True"
    assert sentinel.read_text(encoding="utf-8") == '{"sync": true, "clearml": true}'
    assert json.loads(output.read_text(encoding="utf-8"))["ok"] is True
    capsys.readouterr()
