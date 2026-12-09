from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.learn.build_reference_model import acceptance_result, summarize_test_metrics

pytestmark = pytest.mark.learn


def test_reference_model_requires_independent_test_thresholds() -> None:
    metrics = {
        "map50": 0.60,
        "classes": {"helmet": {"ap50": 0.40}, "vest": {"ap50": 0.55}},
    }
    assert acceptance_result(metrics) == {
        "map50_minimum": 0.60,
        "class_ap50_minimum": 0.40,
        "map50_passed": True,
        "class_ap50_passed": True,
    }


@pytest.mark.parametrize("metrics", [
    {"map50": 0.599, "classes": {"helmet": {"ap50": 0.8}, "vest": {"ap50": 0.8}}},
    {"map50": 0.8, "classes": {"helmet": {"ap50": 0.39}, "vest": {"ap50": 0.8}}},
    {"map50": 0.8, "classes": {"helmet": {"ap50": 0.8}}},
])
def test_reference_model_rejects_failed_or_incomplete_test_thresholds(metrics) -> None:
    result = acceptance_result(metrics)
    assert not (result["map50_passed"] and result["class_ap50_passed"])


def test_ultralytics_test_metrics_are_named_by_class() -> None:
    class Box:
        map50 = 0.7
        ap50 = [0.6, 0.8]
        ap_class_index = [0, 1]

    class Metrics:
        box = Box()

    class Results:
        names = {0: "helmet", 1: "vest"}
        metrics = Metrics()

    assert summarize_test_metrics(Results()) == {
        "map50": 0.7,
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
    assert manifest["test_metrics"]["map50"] >= 0.60
    assert set(manifest["test_metrics"]["classes"]) == {"helmet", "vest"}
    assert all(value["ap50"] >= 0.40 for value in manifest["test_metrics"]["classes"].values())
    assert (asset_root / "notices" / "AGPL-3.0-Ultralytics.txt").is_file()
    assert (asset_root / "examples" / "test_0_prediction.jpg").is_file()
    assert reference_model_path() == checkpoint.resolve()
