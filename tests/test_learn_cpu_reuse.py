"""Regression checks for the CPU lesson profile, provenance and reuse."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from smartrain.services.learn.execution_profile import execution_profile, profile_id_for_device, starting_weights
from smartrain.services.learn.training_cache import train_or_reuse


def test_separate_train_only_starting_model() -> None:
    assert profile_id_for_device("cpu", "ult_01_dataset") == "cpu"
    assert profile_id_for_device("0", "ult_04_predict") == "cuda"
    profile = execution_profile(profile=profile_id_for_device("cpu", "ult_04_predict"), device="cpu")
    assert (profile["train_images"], profile["epochs"], profile["batch"]) == (24, 3, 4)
    model = Path(starting_weights(profile))
    receipt = json.loads(model.with_name("manifest.json").read_text(encoding="utf-8"))
    assert receipt["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert {row["scene_id"] for row in receipt["train"]} == {f"train-{i:04d}" for i in range(48, 168)}
    assert len({row["image_sha256"] for row in receipt["train"]}) == 120


def test_cache_requires_identical_inputs_and_verified_outputs(tmp_path, monkeypatch) -> None:
    pytest.importorskip("ultralytics")
    from smartrain.services.learn import model_validation

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SMART_TRAIN_LEARN_ROOT", str(tmp_path))
    monkeypatch.delenv("SMART_TRAIN_FORCE_RETRAIN", raising=False)
    monkeypatch.setattr(model_validation, "_checkpoint", lambda _: True)
    calls = []

    class Model:
        ckpt_path = tmp_path / "initial.pt"

        def train(self, **kw):
            calls.append(kw["imgsz"])
            folder = Path(kw["project"]) / kw["name"]
            (folder / "weights").mkdir(parents=True, exist_ok=True)
            (folder / "weights/best.pt").write_bytes(b"weights")
            (folder / "args.yaml").write_text(yaml.safe_dump(dict(kw, model=str(self.ckpt_path))), encoding="utf-8")
            (folder / "results.csv").write_text("metrics/mAP50(B)\n0\n0.1\n0.3\n", encoding="utf-8")

    model = Model()
    model.ckpt_path.write_bytes(b"start")

    def exercise(name, size=64, label="0"):
        data = tmp_path / name / "dataset"
        data.mkdir(parents=True, exist_ok=True)
        (data / "data.yaml").write_text(yaml.safe_dump({"path": str(data)}), encoding="utf-8")
        (data / "label.txt").write_text(label, encoding="utf-8")
        train_or_reuse(model.train, project=str(data.parent), name="run", data=str(data / "data.yaml"),
                       device="cpu", batch=4, seed=7, epochs=3, imgsz=size)
        folder = data.parent / "run"
        args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8"))
        assert args["data"] == str(data / "data.yaml")
        assert args["model"] == str(model.ckpt_path)
        return json.loads((folder / "training-source.json").read_text(encoding="utf-8"))["reused"]

    assert not exercise("first")
    old = model.ckpt_path
    model.ckpt_path = tmp_path / "next version" / "initial.pt"
    model.ckpt_path.parent.mkdir()
    old.rename(model.ckpt_path)
    assert exercise("second")
    original = next(tmp_path.glob(".smartrain-learn/**/args.yaml"))
    assert yaml.safe_load(original.read_text(encoding="utf-8"))["model"] == str(old)
    next(tmp_path.glob(".smartrain-learn/**/best.pt")).write_bytes(b"corrupted")
    assert not exercise("third")
    assert not exercise("size", 96)
    assert not exercise("modified", label="1")
    model.ckpt_path.write_bytes(b"changed")
    assert not exercise("start")
    monkeypatch.setenv("SMART_TRAIN_FORCE_RETRAIN", "1")
    assert not exercise("forced")
    assert calls == [64, 64, 96, 64, 64, 64]


def test_short_registry_id_for_absolute_model_paths() -> None:
    from smartrain.workflows.registry.registry_cli import _friendly_name_base

    for path in (r"E:\installation\runtime\assets\learn.pt", "/opt/venv/assets/learn.pt"):
        metadata = {"training_info": {"model": path, "dataset": {"name": "learn_demo", "hash": None}},
                    "timestamps": {"training": {"end": None, "start": None}}}
        assert _friendly_name_base(metadata) == "unknown_learn.pt_learn_demo_nohash"
