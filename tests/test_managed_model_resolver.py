from __future__ import annotations

import json
from pathlib import Path

from smartrain.core.training.managed_model_resolver import (
    RUNTIME_MANIFEST_ENV,
    managed_compute_profile,
    configure_managed_runtime,
    resolve_managed_model,
)


def _configure_runtime(monkeypatch, root: Path, model_rel: str = "assets/models/yolo11n.pt") -> None:
    model = root / model_rel
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"model")
    manifest = root / "runtime-manifest.json"
    manifest.write_text(json.dumps({
        "runtime_root": str(root), "compute_profile": "cpu", "models": {"yolo11n.pt": model_rel}
    }), encoding="utf-8")
    monkeypatch.setenv(RUNTIME_MANIFEST_ENV, str(manifest))


def test_bundled_model_is_resolved_when_registered(tmp_path: Path, monkeypatch) -> None:
    _configure_runtime(monkeypatch, tmp_path / "runtime")
    assert resolve_managed_model("yolo11n.pt") == str((tmp_path / "runtime/assets/models/yolo11n.pt").resolve())
    assert managed_compute_profile() == "cpu"


def test_local_project_model_takes_precedence_over_bundled(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    local = project / "yolo11n.pt"
    local.write_bytes(b"local")
    _configure_runtime(monkeypatch, tmp_path / "runtime")
    monkeypatch.chdir(project)
    assert resolve_managed_model("yolo11n.pt") == str(local.resolve())


def test_bundle_manifest_cannot_escape_runtime_root(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "runtime"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    manifest = root / "runtime-manifest.json"
    manifest.write_text(json.dumps({"runtime_root": str(root), "models": {"yolo11n.pt": "../outside.pt"}}),
                        encoding="utf-8")
    monkeypatch.setenv(RUNTIME_MANIFEST_ENV, str(manifest))
    assert resolve_managed_model("yolo11n.pt") == "yolo11n.pt"


def test_managed_ultralytics_config_is_created_in_user_directory(tmp_path: Path, monkeypatch) -> None:
    import ultralytics.utils

    calls = []

    class Settings:
        def update(self, values):
            calls.append(values)
            settings_file.write_text(json.dumps(values), encoding="utf-8")

    root = tmp_path / "runtime"
    _configure_runtime(monkeypatch, root)
    config_dir = tmp_path / "user-config"
    settings_file = config_dir / "settings.json"
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(ultralytics.utils, "SETTINGS", Settings())

    configure_managed_runtime()

    assert settings_file.is_file()
    assert calls == [{"sync": False, "clearml": False}]
    assert __import__("os").environ["YOLO_AUTOINSTALL"] == "False"
