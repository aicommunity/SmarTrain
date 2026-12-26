from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartrain.run_model_contract.domain.errors import UnifiedCompatibilityError
from smartrain.run_model_contract.gateway import load_target
from smartrain.run_model_contract.io.read.model_adapter import ModelAdapter
from smartrain.run_model_contract.io.read.run_adapter import RunAdapter


def test_equivalence_run_vs_model_for_same_pt_artifact(tmp_path: Path) -> None:
    pt_bytes = b"fake-weights"

    run_dir = tmp_path / "runs" / "ds_a" / "run_1"
    (run_dir / "train" / "weights").mkdir(parents=True, exist_ok=True)
    (run_dir / "train" / "weights" / "best.pt").write_bytes(pt_bytes)
    (run_dir / "training_metadata.json").write_text(
        json.dumps({"training_info": {"task_type": "detection"}}, ensure_ascii=False),
        encoding="utf-8",
    )

    model_dir = tmp_path / "models" / "demo_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "demo_model.pt").write_bytes(pt_bytes)
    (model_dir / "model_manifest.json").write_text(
        json.dumps({"task_type": "detection"}, ensure_ascii=False),
        encoding="utf-8",
    )

    run_payload = RunAdapter().read(str(run_dir))
    model_payload = ModelAdapter().read(str(model_dir))
    assert run_payload.models[0].format == model_payload.models[0].format == "pt"
    assert run_payload.models[0].task_type == model_payload.models[0].task_type == "detection"


def test_external_provider_keeps_its_id_in_both_adapters(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "parts" / "run_1"
    model_dir = tmp_path / "models" / "parts"
    weights = run_dir / "train" / "weights"
    weights.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"fake-weights")
    (model_dir / "parts.pt").write_bytes(b"fake-weights")
    metadata = {"training_info": {"task_type": "detect", "provider": {"id": "CustomProvider"}}}
    for folder in (run_dir, model_dir):
        (folder / "training_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    run = RunAdapter().read(str(run_dir))
    model = ModelAdapter().read(str(model_dir))
    assert run.runs[0].backend_type == "external"
    for ref in (run.models[0], model.models[0]):
        assert ref.backend_type == "external"
        assert ref.provenance["provider_id"] == "CustomProvider"

    manifest = model_dir / "model_manifest.json"
    manifest.write_text(json.dumps({"backend_type": "external"}), encoding="utf-8")
    assert ModelAdapter().read(str(model_dir)).models[0].provenance["provider_id"] == "CustomProvider"

    # Reading metadata does not make an unregistered runtime compatible with .pt.
    with pytest.raises(UnifiedCompatibilityError, match="Incompatible backend_type"):
        load_target(str(model_dir), source_kind="model")

