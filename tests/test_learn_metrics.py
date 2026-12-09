from __future__ import annotations

import hashlib

import pytest

from smartrain.services.learn.job_metrics import collect_metric_summaries, compare_metric_summaries

pytestmark = pytest.mark.learn


def _write_run(root, *, values: str) -> str:
    run = root / "runs" / "detect" / "learn_train"
    run.mkdir(parents=True)
    (run / "args.yaml").write_text("imgsz: 96\nepochs: 3\n", encoding="utf-8")
    csv_path = run / "results.csv"
    csv_path.write_text(
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n" + values,
        encoding="utf-8",
    )
    return str(csv_path)


def test_metric_summary_persists_csv_identity_parameters_and_best_row(tmp_path) -> None:
    result_root = tmp_path / "results"
    result_project = result_root / "job-a" / "project"
    csv_path = _write_run(
        result_project,
        values="0,0.3,0.2,0.4,0.2\n1,0.5,0.4,0.7,0.6\n2,0.4,0.5,0.6,0.3\n",
    )
    payload = open(csv_path, "rb").read()

    summaries = collect_metric_summaries(result_project, result_root)

    assert len(summaries) == 1
    run = summaries[0]
    assert run["path"] == "runs/detect/learn_train/results.csv"
    assert run["sha256"] == hashlib.sha256(payload).hexdigest()
    assert run["run_id"] == "runs/detect/learn_train"
    assert run["epoch_count"] == 3
    assert run["last"]["metrics/mAP50(B)"] == 0.6
    assert run["best"]["metrics/mAP50-95(B)"] == 0.6
    assert run["best_by"] == "metrics/mAP50-95(B)"
    assert run["parameters"]["args"]["imgsz"] == 96
    assert run["metrics"]["metrics/mAP50(B)"] == {
        "value": 0.6, "split": "val", "source": "results.csv:last",
    }


def test_metric_comparison_requires_same_attempt_data_version_and_metric_meaning(tmp_path) -> None:
    result_root = tmp_path / "results"
    previous_root = result_root / "old" / "project"
    current_root = result_root / "new" / "project"
    _write_run(previous_root, values="0,0.3,0.2,0.4,0.2\n")
    _write_run(current_root, values="0,0.5,0.4,0.7,0.6\n")
    previous_metrics = collect_metric_summaries(previous_root, result_root)
    current_metrics = collect_metric_summaries(current_root, result_root)
    shared = {"unit_id": "ult_02_train", "track": "operator", "attempt_id": "attempt-1",
              "state": "passed", "unit_version": 4, "data_fingerprint": "dataset-hash"}
    previous = {**shared, "job_id": "old", "created_at": 10,
                "metric_summaries": previous_metrics}
    current = {**shared, "job_id": "new", "created_at": 20,
               "metric_summaries": current_metrics}

    comparison = compare_metric_summaries(current, [previous, current])

    assert comparison["status"] == "comparable"
    assert comparison["previous_job_id"] == "old"
    assert comparison["runs"][0]["metrics"]["metrics/mAP50(B)"] == {
        "current": 0.7, "previous": 0.4, "delta": pytest.approx(0.3),
        "split": "val", "source": "results.csv:last",
    }
    changed_data = {**current, "data_fingerprint": "other-dataset"}
    rejected = compare_metric_summaries(changed_data, [previous])
    assert rejected["status"] == "unavailable"
    assert "данные изменились" in rejected["reason"]


def test_metric_reader_ignores_external_result_path_and_non_finite_cells(tmp_path) -> None:
    result_root = tmp_path / "results"
    external = tmp_path / "external"
    _write_run(external, values="0,nan,inf,0.4,0.2\n")

    assert collect_metric_summaries(external, result_root) == []
    result_root.mkdir()
    safe = result_root / "job" / "project"
    source = external / "runs" / "detect" / "learn_train"
    target = safe / "runs" / "detect" / "learn_train"
    target.mkdir(parents=True)
    (target / "results.csv").write_bytes((source / "results.csv").read_bytes())
    summaries = collect_metric_summaries(safe, result_root)
    assert len(summaries) == 1
    assert "metrics/precision(B)" not in summaries[0]["metrics"]
    assert "metrics/recall(B)" not in summaries[0]["metrics"]

