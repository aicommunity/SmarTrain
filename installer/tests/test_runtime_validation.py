from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "installer" / "build"))

import runtime_validation  # noqa: E402


def test_course_catalog_accepts_current_18_unit_course() -> None:
    course_root = ROOT / "smartrain" / "courses"

    assert runtime_validation.validate_course_catalog(course_root) == "18 lesson manifests parsed"


def test_course_catalog_rejects_duplicate_unit_ids(tmp_path: Path) -> None:
    (tmp_path / "catalog.toml").write_text(
        '[[units]]\nid = "lesson_one"\n', encoding="utf-8"
    )
    (tmp_path / "labs.toml").write_text(
        '[[units]]\nid = "lesson_one"\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="duplicate Learn unit ids: lesson_one"):
        runtime_validation.validate_course_catalog(tmp_path)


def test_course_catalog_rejects_missing_unit_id(tmp_path: Path) -> None:
    (tmp_path / "catalog.toml").write_text("[[units]]\ntitle = \"Missing ID\"\n", encoding="utf-8")
    (tmp_path / "labs.toml").write_text("units = []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing a non-empty id"):
        runtime_validation.validate_course_catalog(tmp_path)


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
