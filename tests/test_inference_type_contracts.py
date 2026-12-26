"""Compatibility at the CLI, inference report and native evaluation boundaries."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from smartrain.cli_entrypoints.grouped_help import GroupedTyperGroup
from smartrain.services.inference_dataset_export import filter_inference_report_by_classes
from smartrain.services.inference_runtime_helpers import predict_roi_crop


def test_group_help_uses_typer_context_and_formatter_together() -> None:
    group = GroupedTyperGroup(name="demo", epilog="end of help")
    ctx = group.context_class(group)
    formatter = group.make_formatter()
    group.format_options(ctx, formatter)
    group.format_epilog(ctx, formatter)
    assert "--help" in formatter.getvalue()
    assert formatter.getvalue().endswith("end of help\n")


@pytest.mark.parametrize("predictions", [[], [SimpleNamespace(boxes=None)], [SimpleNamespace(boxes=[])]])
def test_roi_empty_result_obeys_all_policies(tmp_path: Path, predictions: list[SimpleNamespace]) -> None:
    src = tmp_path / "frame.png"
    Image.new("RGB", (81, 37)).save(src)
    model = SimpleNamespace(predict=lambda **kwargs: predictions)
    args = Namespace(roi_conf=0.4, roi_on_empty="full_image", _ultralytics_roi_project=str(tmp_path))
    crop = predict_roi_crop(model, str(src), args)
    assert crop == (0, 0, 81, 37) and all(type(value) is int for value in crop)
    args.roi_on_empty = "skip"
    assert predict_roi_crop(model, str(src), args) == (-1, -1, -1, -1)
    args.roi_on_empty = "fail"
    with pytest.raises(RuntimeError, match="No ROI detections"):
        predict_roi_crop(model, str(src), args)


def test_class_filter_keeps_legacy_detections_without_mutating_the_report() -> None:
    hit = {"class_index": 1, "confidence": 0.9}
    row = {"task_outputs": None, "detections": [hit, {"class_index": 2, "confidence": 0.9}]}
    report = {"task_type": "detection", "images": [None, row, {"task_outputs": "invalid"}], "summary": None}
    filtered, skipped = filter_inference_report_by_classes(report, class_ids={1}, conf_min=0.5, conf_max=1.0)
    assert skipped == 1
    assert filtered["images"] == [{"task_outputs": {"detections": [hit]}, "detections": [hit]}]
    assert filtered["summary"] == {
        "images_processed": 1, "images_skipped_no_class": 1, "detections_total": 1, "task_outputs_total": 1,
    }
    assert report["summary"] is None and row["task_outputs"] is None and len(row["detections"]) == 2


def test_native_diagnostics_keep_the_same_matches_and_add_empty_frames() -> None:
    from smartrain.services.testing.backends.native_eval import _build_ultralytics_style_stats, _Gt, _Pred

    gt = [_Gt("frame.jpg", 0, 0, 0, 8, 8)]
    pred = [_Pred("frame.jpg", 0, 0.9, 0, 0, 8, 8)]
    iou = np.asarray([0.5, 0.95], dtype=np.float32)
    ordinary = _build_ultralytics_style_stats(pred, gt, iou)
    deep = _build_ultralytics_style_stats(pred, gt, iou, deep_diagnostics=True, image_paths=["empty.jpg"])
    assert len(ordinary) == 4 and len(deep) == 5
    assert ordinary[0].tolist() == [[True, True]]
    for left, right in zip(ordinary, deep[:4], strict=True):
        np.testing.assert_array_equal(left, right)
    by_name = {row["image_path"]: row for row in deep[4]}
    assert by_name["empty.jpg"]["n_preds"] == 0
    assert by_name["frame.jpg"]["tp_counts_by_iou"] == [1, 1]
