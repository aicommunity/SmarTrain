from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from smartrain.services.learn.demo_dataset import GENERATOR_VERSION

from tools.learn.build_reference_model import (
    ACCEPTANCE_KEYS,
    REFERENCE_CONFIG,
    acceptance_result,
    error_analysis,
    match_frame,
    pick_examples,
    summarize_test_metrics,
)

pytestmark = pytest.mark.learn

LOW, HIGH = REFERENCE_CONFIG["minimum_test_map50"], REFERENCE_CONFIG["maximum_test_map50"]
VISIBLE_ERRORS = {"thresholds": {"0.25": {"tp": 40, "fp": 3, "fn": 5}}}


def _accepted(result: dict) -> bool:
    return all(result[key] for key in ACCEPTANCE_KEYS)


def _metrics(map50: float, map50_95: float = 0.7, helmet: float | None = 0.9, vest: float | None = 0.9) -> dict:
    classes = {name: {"ap50": value} for name, value in (("helmet", helmet), ("vest", vest)) if value is not None}
    return {"map50": map50, "map50_95": map50_95, "classes": classes}


def test_reference_model_accepts_a_good_but_imperfect_model() -> None:
    result = acceptance_result(_metrics((LOW + HIGH) / 2), VISIBLE_ERRORS)
    assert _accepted(result)
    assert result["map50_minimum"] == LOW and result["map50_maximum"] == HIGH
    assert result["errors_minimum"] == REFERENCE_CONFIG["minimum_errors_at_default_conf"]


@pytest.mark.parametrize(("metrics", "errors"), [
    # Too weak: points to broken data or training.
    (_metrics(LOW - 0.05), VISIBLE_ERRORS),
    # Too perfect: the lessons would have no errors to discuss (the v2 reference reached 0.995).
    (_metrics(0.995, 0.9, 0.995, 0.995), VISIBLE_ERRORS),
    (_metrics((LOW + HIGH) / 2, map50_95=REFERENCE_CONFIG["minimum_test_map50_95"] - 0.05), VISIBLE_ERRORS),
    (_metrics((LOW + HIGH) / 2, helmet=REFERENCE_CONFIG["minimum_class_ap50"] - 0.05), VISIBLE_ERRORS),
    (_metrics((LOW + HIGH) / 2, vest=None), VISIBLE_ERRORS),
    ({"map50": (LOW + HIGH) / 2, "classes": {"helmet": {"ap50": 0.8}, "vest": {"ap50": 0.8}}}, VISIBLE_ERRORS),
    # Both kinds of error must be present at the default threshold.
    (_metrics((LOW + HIGH) / 2), {"thresholds": {"0.25": {"tp": 40, "fp": 0, "fn": 5}}}),
    (_metrics((LOW + HIGH) / 2), None),
])
def test_reference_model_rejects_failed_or_incomplete_acceptance(metrics, errors) -> None:
    assert not _accepted(acceptance_result(metrics, errors))


def test_matching_is_class_aware_and_uses_the_most_confident_prediction_first() -> None:
    truth = [(0, (10.0, 10.0, 30.0, 30.0)), (1, (50.0, 50.0, 80.0, 90.0))]
    predictions = [
        (0, 0.9, (11.0, 10.0, 30.0, 31.0)),   # matches the helmet
        (0, 0.4, (10.0, 10.0, 30.0, 30.0)),   # duplicate of the same helmet: a false positive
        (0, 0.7, (50.0, 50.0, 80.0, 90.0)),   # right place, wrong class: a false positive
        (1, 0.2, (52.0, 52.0, 80.0, 88.0)),   # the vest, but under the default threshold
    ]
    assert match_frame(truth, predictions, 0.25) == {"tp": [0], "fp": [2, 1], "fn": [1]}
    assert match_frame(truth, predictions, 0.1) == {"tp": [0, 3], "fp": [2, 1], "fn": []}
    assert match_frame(truth, predictions, 0.95) == {"tp": [], "fp": [], "fn": [0, 1]}


def test_error_analysis_counts_per_threshold_and_picks_trade_off_examples() -> None:
    frames = [
        {"name": "a.jpg", "truth": [(0, (0.0, 0.0, 10.0, 10.0))],
         "predictions": [(0, 0.9, (0.0, 0.0, 10.0, 10.0)), (1, 0.3, (40.0, 40.0, 60.0, 60.0))]},
        {"name": "b.jpg", "truth": [(1, (20.0, 20.0, 40.0, 50.0)), (0, (60.0, 0.0, 70.0, 8.0))],
         "predictions": [(1, 0.45, (20.0, 21.0, 40.0, 50.0)), (0, 0.8, (60.0, 0.0, 70.0, 8.0))]},
    ]
    analysis = error_analysis(frames)
    assert analysis["thresholds"]["0.25"] == {
        "tp": 3, "fp": 1, "fn": 0,
        "classes": {"helmet": {"tp": 2, "fp": 0, "fn": 0}, "vest": {"tp": 1, "fp": 1, "fn": 0}},
    }
    assert analysis["thresholds"]["0.6"]["fp"] == 0 and analysis["thresholds"]["0.6"]["fn"] == 1
    assert pick_examples(analysis) == {"false_positive": "a.jpg", "false_negative": "b.jpg"}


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
    assert manifest["acceptance"] == acceptance_result(manifest["test_metrics"], manifest["test_errors"])
    assert _accepted(manifest["acceptance"])
    assert manifest["dataset"]["generator_version"] == GENERATOR_VERSION
    assert manifest["dataset"]["split_counts"]["test"] >= 60
    assert sum(manifest["test_objects"].values()) == sum(
        row["tp"] + row["fn"] for row in manifest["test_errors"]["thresholds"]["0.25"]["classes"].values())
    assert set(manifest["test_metrics"]["classes"]) == {"helmet", "vest"}
    assert (asset_root / "notices" / "AGPL-3.0-Ultralytics.txt").is_file()
    for example in manifest["test_errors"]["examples"].values():
        assert (asset_root / example["image"]).is_file()
        # The lesson shows the same picture from its illustrations folder.
        illustration = asset_root.parents[1] / "illustrations" / Path(example["image"]).name
        assert illustration.read_bytes() == (asset_root / example["image"]).read_bytes()
    assert reference_model_path() == checkpoint.resolve()
