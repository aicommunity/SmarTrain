from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.learn.build_reference_model import acceptance_result, summarize_test_metrics

pytestmark = pytest.mark.learn


def _accepted(result: dict) -> bool:
    return all(result[key] for key in ("map50_passed", "map50_95_passed", "class_ap50_passed"))


def test_reference_model_requires_independent_test_thresholds() -> None:
    metrics = {
        "map50": 0.95,
        "map50_95": 0.80,
        "classes": {"helmet": {"ap50": 0.90}, "vest": {"ap50": 0.97}},
    }
    assert acceptance_result(metrics) == {
        "map50_minimum": 0.95,
        "map50_95_minimum": 0.80,
        "class_ap50_minimum": 0.90,
        "map50_passed": True,
        "map50_95_passed": True,
        "class_ap50_passed": True,
    }


@pytest.mark.parametrize("metrics", [
    # The old 0.6 floor accepted a rebuild that lost a third of the expected quality.
    {"map50": 0.70, "map50_95": 0.85, "classes": {"helmet": {"ap50": 0.95}, "vest": {"ap50": 0.95}}},
    {"map50": 0.99, "map50_95": 0.60, "classes": {"helmet": {"ap50": 0.99}, "vest": {"ap50": 0.99}}},
    {"map50": 0.99, "map50_95": 0.85, "classes": {"helmet": {"ap50": 0.85}, "vest": {"ap50": 0.99}}},
    {"map50": 0.99, "map50_95": 0.85, "classes": {"helmet": {"ap50": 0.99}}},
    {"map50": 0.99, "classes": {"helmet": {"ap50": 0.99}, "vest": {"ap50": 0.99}}},
])
def test_reference_model_rejects_failed_or_incomplete_test_thresholds(metrics) -> None:
    assert not _accepted(acceptance_result(metrics))


def test_ultralytics_test_metrics_are_named_by_class() -> None:
    class Box:
        map50 = 0.7
        map = 0.5
        ap50 = [0.6, 0.8]
        ap_class_index = [0, 1]

    class Metrics:
        box = Box()

    class Results:
        names = {0: "helmet", 1: "vest"}
        metrics = Metrics()

    assert summarize_test_metrics(Results()) == {
        "map50": 0.7,
        "map50_95": 0.5,
        "classes": {"helmet": {"ap50": 0.6}, "vest": {"ap50": 0.8}},
    }


def test_packaged_reference_checkpoint_has_matching_provenance_and_license() -> None:
    from smartrain.core.training.course_reference_model import reference_model_path

    asset_root = Path(__file__).parents[1] / "smartrain" / "courses" / "assets" / "learn_reference"
    checkpoint = asset_root / "checkpoint" / "smartrain-learn-reference.pt"
    manifest = json.loads((asset_root / "reference-manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    assert manifest["accepted"] is True
    assert manifest["checkpoint"]["sha256"] == digest
    assert _accepted(acceptance_result(manifest["test_metrics"]))
    assert manifest["acceptance"] == acceptance_result(manifest["test_metrics"])
    assert set(manifest["test_metrics"]["classes"]) == {"helmet", "vest"}
    assert (asset_root / "notices" / "AGPL-3.0-Ultralytics.txt").is_file()
    assert (asset_root / "examples" / "test_0_prediction.jpg").is_file()
    assert reference_model_path() == checkpoint.resolve()
