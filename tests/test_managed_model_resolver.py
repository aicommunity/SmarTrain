from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from smartrain.core.training.managed_model_resolver import (
    LEARN_ROOT_ENV,
    PINNED_MODELS,
    RUNTIME_MANIFEST_ENV,
    configure_managed_runtime,
    learn_model_cache_dir,
    managed_compute_profile,
    prefetch_learn_model,
    resolve_managed_model,
    verified_cached_model,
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
    model_data = b"model"
    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", {
        "sha256": hashlib.sha256(model_data).hexdigest(), "size": len(model_data),
    })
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
    # A legitimate fallback in the developer's Learn cache must not mask this test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(LEARN_ROOT_ENV, raising=False)
    root = tmp_path / "runtime"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    manifest = root / "runtime-manifest.json"
    manifest.write_text(json.dumps({"runtime_root": str(root), "models": {"yolo11n.pt": "../outside.pt"}}),
                        encoding="utf-8")
    monkeypatch.setenv(RUNTIME_MANIFEST_ENV, str(manifest))
    assert resolve_managed_model("yolo11n.pt") == "yolo11n.pt"
    monkeypatch.setenv(LEARN_ROOT_ENV, str(tmp_path / "empty-learn"))
    with pytest.raises(FileNotFoundError):
        resolve_managed_model("yolo11n.pt")


def test_verified_learn_cache_is_used_after_project_and_runtime_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(RUNTIME_MANIFEST_ENV, raising=False)
    model_data = b"pinned model bytes"
    spec = {"version": "test", "url": "https://example.invalid/model.pt",
            "sha256": hashlib.sha256(model_data).hexdigest(), "size": len(model_data),
            "license": "test"}
    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", spec)
    root = tmp_path / "learn"
    monkeypatch.setenv(LEARN_ROOT_ENV, str(root))
    cached = learn_model_cache_dir(root) / "yolo11n.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(model_data)
    monkeypatch.chdir(tmp_path)

    assert verified_cached_model("yolo11n.pt", root) == cached.resolve()
    assert resolve_managed_model("yolo11n.pt") == str(cached.resolve())

    project_model = tmp_path / "yolo11n.pt"
    project_model.write_bytes(b"project model")
    assert resolve_managed_model("yolo11n.pt") == str(project_model.resolve())


def test_corrupt_learn_cache_is_never_resolved(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(RUNTIME_MANIFEST_ENV, raising=False)
    monkeypatch.setenv(LEARN_ROOT_ENV, str(tmp_path))
    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", {"sha256": "0" * 64, "size": 7})
    cache = learn_model_cache_dir(tmp_path) / "yolo11n.pt"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"corrupt")
    assert verified_cached_model("yolo11n.pt", tmp_path) is None
    with pytest.raises(FileNotFoundError, match="--prefetch"):
        resolve_managed_model("yolo11n.pt")


def test_learn_cache_is_not_consulted_by_unmanaged_cli(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(RUNTIME_MANIFEST_ENV, raising=False)
    monkeypatch.delenv(LEARN_ROOT_ENV, raising=False)
    model_data = b"pinned model bytes"
    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", {
        "sha256": hashlib.sha256(model_data).hexdigest(), "size": len(model_data),
    })
    monkeypatch.chdir(tmp_path)
    cached = learn_model_cache_dir(tmp_path / "SmarTrain-Learn") / "yolo11n.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(model_data)
    assert resolve_managed_model("yolo11n.pt") == "yolo11n.pt"


def test_prefetch_downloads_verifies_and_atomically_installs_model(tmp_path: Path, monkeypatch) -> None:
    from smartrain.core.training import managed_model_resolver as resolver

    model_data = b"exact pinned fixture"
    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", {
        "version": "test", "url": "https://example.invalid/model.pt",
        "sha256": hashlib.sha256(model_data).hexdigest(), "size": len(model_data),
        "license": "test",
    })
    monkeypatch.setattr(resolver.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(model_data))

    path = prefetch_learn_model("yolo11n.pt", tmp_path)

    assert path.read_bytes() == model_data
    assert verified_cached_model("yolo11n.pt", tmp_path) == path
    assert list(path.parent.glob("*.part")) == []


def test_prefetch_rejects_bad_hash_without_leaving_partial_file(tmp_path: Path, monkeypatch) -> None:
    from smartrain.core.training import managed_model_resolver as resolver

    monkeypatch.setitem(PINNED_MODELS, "yolo11n.pt", {
        "version": "test", "url": "https://example.invalid/model.pt",
        "sha256": "0" * 64, "size": 5, "license": "test",
    })
    monkeypatch.setattr(resolver.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"wrong"))

    with pytest.raises(ValueError, match="SHA-256"):
        prefetch_learn_model("yolo11n.pt", tmp_path)

    cache = learn_model_cache_dir(tmp_path)
    assert not (cache / "yolo11n.pt").exists()
    assert list(cache.iterdir()) == []


def test_managed_ultralytics_config_is_created_in_user_directory(tmp_path: Path, monkeypatch) -> None:
    import ultralytics.utils

    calls = []

    class Settings:
        def __init__(self, path):
            self.file = path

        def update(self, values):
            calls.append(values)
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(values), encoding="utf-8")

    root = tmp_path / "runtime"
    _configure_runtime(monkeypatch, root)
    config_dir = tmp_path / "user-config"
    settings_file = config_dir / "Ultralytics" / "settings.json"
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(ultralytics.utils, "SETTINGS", Settings(settings_file))

    configure_managed_runtime()

    assert settings_file.is_file()
    custom = b'{"sync":true,"clearml":true,"custom":"keep"}'
    settings_file.write_bytes(custom)
    configure_managed_runtime()
    assert settings_file.read_bytes() == custom
    assert calls == [{"sync": False, "clearml": False}]
    assert __import__("os").environ["YOLO_AUTOINSTALL"] == "False"


def test_managed_runtime_leaves_other_settings_untouched(tmp_path: Path, monkeypatch) -> None:
    import ultralytics.utils

    _configure_runtime(monkeypatch, tmp_path / "runtime")
    config_dir = tmp_path / "managed"
    config_dir.mkdir()
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(config_dir))

    class Settings:
        file = tmp_path / "outside" / "Ultralytics" / "settings.json"

        def update(self, values):
            pytest.fail("Unrelated config roots must be left alone")

    monkeypatch.setattr(ultralytics.utils, "SETTINGS", Settings())
    configure_managed_runtime()


def test_ignored_flat_settings_do_not_prevent_safe_defaults(tmp_path: Path, monkeypatch) -> None:
    """Ultralytics never reads this file, so skipping the defaults would leave sync enabled."""
    import ultralytics.utils

    _configure_runtime(monkeypatch, tmp_path / "runtime")
    config_dir = tmp_path / "managed"
    config_dir.mkdir()
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(config_dir))
    flat = config_dir / "settings.json"
    flat.write_text('{"sync":false}', encoding="utf-8")
    calls = []

    class Settings:
        file = config_dir / "Ultralytics" / "settings.json"

        def update(self, values):
            calls.append(values)

    monkeypatch.setattr(ultralytics.utils, "SETTINGS", Settings())
    configure_managed_runtime()
    assert calls == [{"sync": False, "clearml": False}]
    assert flat.read_text(encoding="utf-8") == '{"sync":false}'
