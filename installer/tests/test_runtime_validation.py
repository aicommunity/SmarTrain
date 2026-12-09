from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "installer" / "build"))

import runtime_validation  # noqa: E402


def test_required_runtime_imports_do_not_require_clearml(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {
        "albumentations": SimpleNamespace(),
        "cv2": SimpleNamespace(__version__="test-cv2"),
        "onnx": SimpleNamespace(),
        "onnxruntime": SimpleNamespace(__version__="test-onnxruntime"),
        "sahi": SimpleNamespace(),
        "torch": SimpleNamespace(__version__="test-torch"),
        "torchvision": SimpleNamespace(__version__="test-torchvision"),
        "ultralytics": SimpleNamespace(__version__="test-ultralytics"),
    }
    original_import = builtins.__import__

    def import_without_clearml(name, *args, **kwargs):
        if name == "clearml":
            raise AssertionError("ClearML must not be a required runtime import")
        if name in versions:
            return versions[name]
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_clearml)

    assert runtime_validation.validate_required_imports() == (
        "torch=test-torch; torchvision=test-torchvision; "
        "ultralytics=test-ultralytics; cv2=test-cv2; onnxruntime=test-onnxruntime"
    )


def test_clearml_upload_shows_optional_extra_when_clearml_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "clearml", None)
    from smartrain.workflows.analyze.clearml_upload import upload_run

    with pytest.raises(ImportError, match=r"smartrain\[clearml\]"):
        upload_run(str(tmp_path / "run"))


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
