import hashlib
import json
import zipfile

import pytest
import yaml

from smartrain.services.learn.checking import check_task
from smartrain.services.learn.demo_dataset import write_yolo_split_dataset

pytestmark = pytest.mark.learn


def test_json_metric_contract_rejects_non_finite_and_out_of_range_values(tmp_path) -> None:
    from smartrain.services.learn.checking import _evaluate_static

    report_path = tmp_path / "validation.json"
    report_path.write_text('{"metrics":{"map50":0.72},"per_class":[{},{}]}', encoding="utf-8")
    condition = {"kind": "json_number_between", "path": "validation.json",
                 "json_path": "metrics.map50", "minimum": 0.0, "maximum": 1.0}
    ok, detail = _evaluate_static(condition, tmp_path, {})
    assert ok and "0.72" in detail
    report_path.write_text('{"metrics":{"map50":NaN},"per_class":[{},{}]}', encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]
    report_path.write_text('{"metrics":{"map50":1.01},"per_class":[{},{}]}', encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]
    list_condition = {"kind": "json_list_length_gte", "path": "validation.json",
                      "json_path": "per_class", "minimum": 2}
    assert _evaluate_static(list_condition, tmp_path, {})[0]


def test_training_run_image_size_requires_consistent_metadata_and_ultralytics_args(tmp_path) -> None:
    from smartrain.services.learn.checking import _evaluate_static

    run = tmp_path / "runs" / "detect" / "train"
    run.mkdir(parents=True)
    (run / "training_metadata.json").write_text(json.dumps({
        "status": {"training": {"success": True}},
        "training_info": {
            "hyperparameters": {"image_size": 96},
            "ultralytics_train": {"imgsz": 96},
        },
    }), encoding="utf-8")
    (run / "args.yaml").write_text("imgsz: 96\nepochs: 1\n", encoding="utf-8")
    condition = {"kind": "training_run_image_size", "expected": 96}

    ok, detail = _evaluate_static(condition, tmp_path, {})
    assert ok and "metadata" in detail and "args.yaml" in detail

    metadata_path = run / "training_metadata.json"
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["training_info"]["ultralytics_train"]["imgsz"] = 64
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    ok, detail = _evaluate_static(condition, tmp_path, {})
    assert not ok and "ultralytics_train.imgsz=64" in detail

    payload["training_info"]["ultralytics_train"]["imgsz"] = 96
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    (run / "args.yaml").write_text("imgsz: 64\nepochs: 1\n", encoding="utf-8")
    ok, detail = _evaluate_static(condition, tmp_path, {})
    assert not ok and "imgsz=64" in detail


def test_analyze_selection_requires_two_real_comparable_runs_and_the_best_metric(tmp_path) -> None:
    import csv

    from smartrain.services.learn.checking import _evaluate_static

    project = tmp_path
    report_dir = project / "analytics"
    report_dir.mkdir()
    run_rows = []
    comparison = {}
    for image_size, metric in ((64, 0.62), (96, 0.71)):
        run_rel = f"runs/learn_demo/run_{image_size}"
        run_dir = project / run_rel
        train_dir = run_dir / "train-ultralytics"
        train_dir.mkdir(parents=True)
        (train_dir / "args.yaml").write_text(f"imgsz: {image_size}\nepochs: 1\n", encoding="utf-8")
        with (train_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "metrics/mAP50-95(B)"])
            writer.writeheader()
            writer.writerow({"epoch": 1, "metrics/mAP50-95(B)": metric})
        (run_dir / "best.pt").write_bytes(b"checkpoint")
        (run_dir / "training_metadata.json").write_text(json.dumps({
            "status": {"training": {"success": True}},
            "training_info": {
                "dataset": {"name": "learn_demo", "hash": "same-dataset"},
                "hyperparameters": {"image_size": image_size},
                "ultralytics_train": {"imgsz": image_size},
            },
        }), encoding="utf-8")
        comparison[f"imgsz_{image_size}"] = run_rel
        run_rows.append({
            "run_dir": str(run_dir), "dataset_name": "learn_demo", "dataset_hash": "same-dataset",
            "training_ok": "True", "train_image_size": str(image_size),
            "train_best_metrics/mAP50-95(B)": str(metric),
        })

    with (report_dir / "runs_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    (report_dir / "comparison_runs.json").write_text(json.dumps(comparison), encoding="utf-8")
    answer = {
        "selected_run": comparison["imgsz_96"], "imgsz": 96,
        "metric_name": "train_best_metrics/mAP50-95(B)", "metric_value": 0.71,
        "metric_source": "analytics/runs_summary.csv:train_best_metrics/mAP50-95(B)",
    }
    answer_path = project / "analysis_answer.json"
    answer_path.write_text(json.dumps(answer), encoding="utf-8")
    condition = {"kind": "analysis_comparison_contract", "require_answer": True}
    ok, detail = _evaluate_static(condition, project, {})
    assert ok and "0.71" in detail

    answer["selected_run"] = comparison["imgsz_64"]
    answer["imgsz"] = 64
    answer["metric_value"] = 0.62
    answer_path.write_text(json.dumps(answer), encoding="utf-8")
    ok, detail = _evaluate_static(condition, project, {})
    assert not ok and "максимальным" in detail
    for field, value, code in (("metric_value", 0.99, "analysis_metric_mismatch"),
                               ("selected_run", "runs/unknown", "analysis_run_unknown")):
        answer_path.write_text(json.dumps({**answer, field: value}), encoding="utf-8")
        assert code in _evaluate_static(condition, project, {})[1]


def test_registry_promotion_requires_same_run_checkpoint_and_test_metrics(tmp_path) -> None:
    from smartrain.services.learn.checking import _evaluate_static

    project = tmp_path
    run_rel = "runs/learn_demo/run_96"
    run_dir = project / run_rel
    (run_dir / "models").mkdir(parents=True)
    (run_dir / "tests").mkdir()
    source_info = {
        "model": "yolo11n.pt", "dataset": {"name": "learn_demo", "hash": "dataset-hash"},
        "hyperparameters": {"image_size": 96}, "ultralytics_train": {"imgsz": 96},
    }
    (run_dir / "models" / "best.pt").write_bytes(b"trained-weight")
    (run_dir / "tests" / "test_metrics.csv").write_text("metric,value\nmAP50-95,0.7\n", encoding="utf-8")
    source_metadata = {
        "status": {"training": {"success": True}}, "training_info": source_info,
        "paths": {"best_model": "models/best.pt"},
        "test_artifacts_by_format": {"pt": {
            "target_path": "models/best.pt", "metrics_csv": "tests/test_metrics.csv", "status": "ok",
        }},
    }
    (run_dir / "training_metadata.json").write_text(json.dumps(source_metadata), encoding="utf-8")
    script = project / "setup_and_test.py"
    script.write_text("PROMOTE_TO_REGISTRY = True\n", encoding="utf-8")
    (project / "tested_run.json").write_text(json.dumps({"run_id": run_rel}), encoding="utf-8")

    model_dir = project / "models" / "registered_demo"
    (model_dir / "models").mkdir(parents=True)
    (model_dir / "tests").mkdir()
    (model_dir / "models" / "best.pt").write_bytes(b"trained-weight")
    (model_dir / "tests" / "test_metrics.csv").write_bytes((run_dir / "tests" / "test_metrics.csv").read_bytes())
    (model_dir / "training_metadata.json").write_text(json.dumps(source_metadata), encoding="utf-8")
    (model_dir / "model_manifest.json").write_text(json.dumps({
        "source_run_relative": run_rel, "weights_file": "models/best.pt",
    }), encoding="utf-8")
    (project / "registry_selection.json").write_text(json.dumps({
        "run_id": run_rel, "model_manifest": "models/registered_demo/model_manifest.json",
    }), encoding="utf-8")

    condition = {"kind": "registry_promotion_contract"}
    ok, detail = _evaluate_static(condition, project, {})
    assert ok and "SHA-256" in detail

    (model_dir / "models" / "best.pt").write_bytes(b"different-weight")
    ok, detail = _evaluate_static(condition, project, {})
    assert not ok and "Хеш весов" in detail

    (model_dir / "models" / "best.pt").write_bytes(b"trained-weight")
    (model_dir / "tests" / "test_metrics.csv").write_text("metric,value\nmAP50-95,0.2\n", encoding="utf-8")
    ok, detail = _evaluate_static(condition, project, {})
    assert not ok and "метрики" in detail.casefold()


def test_predict_transfer_requires_edited_conf_and_real_test_frame_provenance(tmp_path, monkeypatch) -> None:
    # This fixture tests report structure; inference itself is covered by the worker integration tests.
    monkeypatch.setattr("smartrain.services.learn.checking.verify_model", lambda *args: (True, "worker verified"))
    from smartrain.services.learn.checking import _evaluate_static

    image = tmp_path / "dataset" / "test" / "images" / "frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"test-frame")
    checkpoint = tmp_path / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    output_dirs = {
        name: tmp_path / "runs" / "detect" / name
        for name in ("learn_predict_conf025", "learn_predict_selected", "learn_predict_reference")
    }
    for name, output_dir in output_dirs.items():
        output_dir.mkdir(parents=True)
        (output_dir / "frame.jpg").write_bytes(f"predicted {name}".encode())
    from smartrain.core.training.course_reference_model import reference_model_path

    reference_path = reference_model_path()
    script = tmp_path / "predict.py"
    script.write_text(
        'parser.add_argument("--conf", type=float, default=0.01)\n'
        'def predict_at(selected_model, confidence, name):\n'
        '    return selected_model.predict(source=str(source), conf=confidence, imgsz=64)\n'
        'baseline = predict_at(model, 0.25, "learn_predict_conf025")\n'
        'selected = predict_at(model, args.conf, "learn_predict_selected")\n'
        'reference_path = reference_model_path()\n'
        'reference_model = YOLO(str(reference_path))\n'
        'reference = predict_at(reference_model, args.conf, "learn_predict_reference")\n',
        encoding="utf-8",
    )
    frame = {"name": "frame.jpg", "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
             "box_count": 1, "class_counts": {"0": 1}}
    selected_frame = {**frame, "box_count": 2, "class_counts": {"0": 2}}
    reference_frame = {**frame, "box_count": 3, "class_counts": {"0": 2, "1": 1}}
    report = {
        "checkpoint": "runs/detect/learn_train/weights/best.pt",
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "reference": {
            "conf": 0.01,
            "imgsz": 64,
            "frames": [reference_frame],
            "output_dir": "runs/detect/learn_predict_reference",
            "checkpoint": "course:assets/learn_reference/checkpoint/smartrain-learn-reference.pt",
            "checkpoint_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        },
        "baseline": {"conf": 0.25, "imgsz": 64, "frames": [frame],
                     "output_dir": "runs/detect/learn_predict_conf025"},
        "selected": {"conf": 0.01, "imgsz": 64, "frames": [selected_frame],
                     "output_dir": "runs/detect/learn_predict_selected"},
    }
    report_path = tmp_path / "runs" / "detect" / "learn_predict_comparison" / "prediction_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    condition = {"kind": "prediction_comparison", "report": str(report_path.relative_to(tmp_path)),
                 "script": "predict.py", "expected_selected_conf": 0.01}

    assert _evaluate_static(condition, tmp_path, {})[0]
    report["selected"]["frames"][0]["box_count"] = 0
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]
    report["selected"]["frames"] = [None]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]


def test_reference_model_comparison_requires_same_contract_and_finite_metrics(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("smartrain.services.learn.checking.verify_model", lambda *args: (True, "worker verified"))
    (tmp_path / "owned.pt").write_bytes(b"fixture")
    from smartrain.core.training.course_reference_model import reference_model_path
    from smartrain.services.learn.checking import _evaluate_static

    script = tmp_path / "val.py"
    script.write_text(
        'parser.add_argument("--imgsz", type=int, default=64)\n'
        "model = YOLO(str(weights))\n"
        "model_results = model.val(data=str(ds / 'data.yaml'), imgsz=args.imgsz, device=device)\n"
        "reference_path = reference_model_path()\n"
        "reference_model = YOLO(str(reference_path))\n"
        "reference_results = reference_model.val(data=str(ds / 'data.yaml'), imgsz=args.imgsz, device=device)\n",
        encoding="utf-8",
    )
    metric_names = ("precision", "recall", "map50", "map50_95")
    metrics = {name: 0.5 for name in metric_names}
    per_class = [{"name": name, **metrics} for name in ("helmet", "vest")]
    for relative in ("runs/detect/learn_val", "runs/detect/learn_reference_val"):
        result_dir = tmp_path / relative
        result_dir.mkdir(parents=True)
        (result_dir / "BoxPR_curve.png").write_bytes(b"fresh validation curve")
    report_path = tmp_path / "runs/detect/learn_val/validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "imgsz": 64,
        "checkpoint": "owned.pt", "checkpoint_sha256": hashlib.sha256(b"fixture").hexdigest(),
        "result_dir": "runs/detect/learn_val",
        "metrics": metrics,
        "per_class": per_class,
        "reference": {
            "imgsz": 64,
            "result_dir": "runs/detect/learn_reference_val",
            "metrics": metrics,
            "per_class": per_class,
            "checkpoint_sha256": hashlib.sha256(reference_model_path().read_bytes()).hexdigest(),
        },
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    condition = {"kind": "reference_model_comparison", "expected_imgsz": 64, "script": "val.py"}

    assert _evaluate_static(condition, tmp_path, {})[0]
    report["reference"]["metrics"]["map50"] = float("nan")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]

    report["reference"]["metrics"]["map50"] = 0.5
    report["imgsz"] = 96
    report["reference"]["imgsz"] = 96
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]


def test_onnx_parity_report_must_match_real_files_frames_and_size(tmp_path, monkeypatch) -> None:
    # This fixture tests report structure; inference itself is covered by the worker integration tests.
    monkeypatch.setattr("smartrain.services.learn.checking.verify_model", lambda *args: (True, "worker verified"))
    from smartrain.services.learn.checking import _evaluate_static

    weights = tmp_path / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
    onnx_path = weights.with_suffix(".onnx")
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"checkpoint")
    onnx_path.write_bytes(b"onnx model")
    image = tmp_path / "dataset" / "test" / "images" / "frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"frame")
    script = tmp_path / "export.py"
    script.write_text('parser.add_argument("--imgsz", type=int, default=64)\n', encoding="utf-8")
    payload = {
        "status": "passed", "input_shape": [1, 3, 64, 64], "rtol": 1e-3, "atol": 1e-4,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "comparisons": [{"image": "frame.jpg", "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                         "max_abs_error": 0.00001}],
    }
    report = tmp_path / "runs" / "detect" / "learn_export" / "parity_report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(payload), encoding="utf-8")
    condition = {"kind": "onnx_parity_report", "script": "export.py", "imgsz": 64,
                 "weights": "runs/detect/learn_train/weights/best.pt",
                 "onnx": "runs/detect/learn_train/weights/best.onnx",
                 "images": "dataset/test/images", "report": "runs/detect/learn_export/parity_report.json",
                 "minimum_frames": 1}

    assert _evaluate_static(condition, tmp_path, {})[0]
    payload["input_shape"] = [1, 3, 96, 96]
    report.write_text(json.dumps(payload), encoding="utf-8")
    assert not _evaluate_static(condition, tmp_path, {})[0]


def test_workspace_transfer_requires_a_correct_readme_map_and_created_layout(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    readme = project / "README.md"
    readme.write_text(
        "```yaml\nworkspace_check:\n  source: raw_data\n  working_data: datasets\n  results: runs\n```\n",
        encoding="utf-8",
    )
    passed = check_task("st_01_workspace_transfer", project, device="cpu")
    assert passed["ok"] is True
    assert passed["check_version"] == 2

    readme.write_text(
        "```yaml\nworkspace_check:\n  source: datasets\n  working_data: datasets\n  results: runs\n```\n",
        encoding="utf-8",
    )
    failed = check_task("st_01_workspace_transfer", project, device="cpu")
    assert failed["ok"] is False
    assert "workspace_check.source" in failed["detail"]


def test_scan_transfer_requires_a_new_dataset_key_not_just_a_repeat_scan(tmp_path) -> None:
    import shutil

    from smartrain.services.learn.resources import course_resource_path

    project = tmp_path / "project"
    shutil.copytree(course_resource_path("starters/st_02_scan"), project)
    import runpy
    from pathlib import Path
    solutions = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"]
    (project / "solution.py").write_text(solutions["st_02_scan"], encoding="utf-8")
    starter = project / "setup_and_scan.py"
    unchanged = check_task("st_02_scan_transfer", project, device="cpu")
    assert unchanged["ok"] is False
    assert "DATASET_NAME" in unchanged["detail"]

    code = starter.read_text(encoding="utf-8").replace('DATASET_NAME = "learn_demo"', 'DATASET_NAME = "learn_transfer"')
    starter.write_text(code, encoding="utf-8")
    transferred = check_task("st_02_scan_transfer", project, device="cpu")
    assert transferred["ok"] is True, transferred["detail"]


def test_merge_transfer_checks_vest_labels_are_remapped_and_helmet_is_removed(tmp_path) -> None:
    import shutil

    from smartrain.services.learn.demo_dataset import write_yolo_split_dataset
    from smartrain.services.learn.resources import course_resource_path

    project = tmp_path / "project"
    shutil.copytree(course_resource_path("starters/st_03_merge"), project)
    # The versioned generator creates disjoint train/val/test scenes itself.
    write_yolo_split_dataset(project / "raw_data", name="learn_demo", per_split=12)
    starter = project / "setup_and_merge.py"
    unchanged = check_task("st_03_merge_transfer", project, device="cpu")
    assert unchanged["ok"] is False
    starter.write_text(starter.read_text(encoding="utf-8") + "\n# Комментарий не заменяет изменение условия.\n", encoding="utf-8")
    comment_only = check_task("st_03_merge_transfer", project, device="cpu")
    assert comment_only["ok"] is False

    code = starter.read_text(encoding="utf-8").replace('CLASSES = "helmet,vest"', 'CLASSES = "vest"')
    starter.write_text(code, encoding="utf-8")
    transferred = check_task("st_03_merge_transfer", project, device="cpu")
    assert transferred["ok"] is True, transferred["detail"]


def test_prep_lab_requires_strategy_change_and_real_rare_class_growth(tmp_path) -> None:
    import shutil

    from smartrain.services.learn.resources import course_resource_path

    project = tmp_path / "project"
    shutil.copytree(course_resource_path("starters/lab_01_prep"), project)
    import runpy
    from pathlib import Path
    solutions = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"]
    (project / "solution.py").write_text(solutions["lab_01_prep"], encoding="utf-8")

    practice = check_task("lab_01_prep_practice", project, device="cpu", workdir=tmp_path / "out")
    assert practice["ok"] is True, practice["detail"]
    assert "vest 2→2" in practice["detail"]
    frames = list((tmp_path / "out/project/raw_data/prep_source").glob("*/images/*.jpg"))
    assert len(frames) == len({hashlib.sha256(p.read_bytes()).digest() for p in frames}) == 24

    unchanged = check_task("lab_01_prep_transfer", project, device="cpu")
    assert unchanged["ok"] is False
    assert "'copy'" in unchanged["detail"]

    starter = project / "prep.py"
    starter.write_text(
        starter.read_text(encoding="utf-8").replace('STRATEGY = "copy"', 'STRATEGY = "oversample"'),
        encoding="utf-8",
    )
    transferred = check_task("lab_01_prep_transfer", project, device="cpu")
    assert transferred["ok"] is True, transferred["detail"]
    assert "vest 2→" in transferred["detail"]


@pytest.mark.parametrize(("device", "profile", "epochs", "batch"), [("cpu", "cpu", 1, 1), ("0", "cuda", 20, 8)])
def test_knob_runs_contract_checks_source_args_csv_and_report(tmp_path, device, profile, epochs, batch) -> None:
    import csv

    from smartrain.services.learn.checking import _evaluate_static

    project = tmp_path
    (project / "compare_knobs.py").write_text("SIZE_A = 64\nSIZE_B = 96\n", encoding="utf-8")
    runs = []
    for name, imgsz, metric in (("knob_a", 64, 0.4), ("knob_b", 96, 0.5)):
        run = project / "runs" / "detect" / name
        (run / "weights").mkdir(parents=True)
        (run / "weights" / "best.pt").write_bytes(b"checkpoint")
        args = {"imgsz": imgsz, "epochs": epochs, "batch": batch, "device": device,
                "model": "model.pt", "data": "dataset/data.yaml"}
        (run / "args.yaml").write_text(yaml.safe_dump(args), encoding="utf-8")
        with (run / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "metrics/mAP50(B)"])
            writer.writeheader()
            for epoch in range(epochs):
                writer.writerow({"epoch": epoch, "metrics/mAP50(B)": metric})
        runs.append({"name": name, "imgsz": imgsz, "epochs": epochs, "batch": batch, "device": device,
                     "model": "model.pt", "data": "dataset/data.yaml", "time_s": 1.25,
                     "metrics": {"mAP50(B)": metric},
                     "metrics_source": f"runs/detect/{name}/results.csv:last",
                     "args_path": f"runs/detect/{name}/args.yaml",
                     "checkpoint_path": f"runs/detect/{name}/weights/best.pt"})
    report_path = project / "runs" / "detect" / "knob_comparison.json"
    report_path.write_text(json.dumps({"schema_version": 1, "runs": runs}), encoding="utf-8")
    condition = {"kind": "knob_runs_contract", "script": "compare_knobs.py", "expected_sizes": [64, 96],
                 "report": "runs/detect/knob_comparison.json",
                 "expected_epochs_by_profile": {"cpu": 1, "cuda": 20}, "expected_batch": 1}
    context = {"learn_execution": {"id": profile, "device": device, "epochs": epochs}}
    ok, detail = _evaluate_static(condition, project, context)
    assert ok and "args.yaml" in detail

    run_b_args = project / "runs" / "detect" / "knob_b" / "args.yaml"
    run_b_args.write_text(yaml.safe_dump({**yaml.safe_load(run_b_args.read_text()), "batch": 2}), encoding="utf-8")
    ok, detail = _evaluate_static(condition, project, context)
    assert not ok and "batch" in detail
    assert not _evaluate_static({**condition, "expected_sizes": [64, 128]}, project, context)[0]


@pytest.mark.parametrize("device", ["0", "cuda:0"])
def test_cuda_training_avoids_the_extra_amp_download(monkeypatch, device):
    from smartrain.services.learn.execution_profile import execution_profile
    from smartrain.services.learn.training_cache import train_or_reuse

    profile = execution_profile(profile="cuda", validate_device=False)
    assert (profile["train_images"], profile["epochs"], profile["batch"]) == (240, 20, 8)
    calls = []
    train_or_reuse(lambda **kw: calls.append(kw), device=device, batch=profile["batch"])
    assert calls == [{"device": device, "batch": 8, "amp": False, "workers": 0}]
    monkeypatch.delenv("SMART_TRAIN_LEARN_ROOT", raising=False)
    train_or_reuse(lambda **kw: calls.append(kw), device="cpu", batch=4)
    assert calls[-1] == {"device": "cpu", "batch": 4}


def test_learn_execution_profile_contract_checks_data_and_training_arguments(tmp_path, monkeypatch) -> None:
    from smartrain.services.learn.checking import _evaluate_static

    profiles = {
        "cpu": {"id": "cpu", "dataset_profile": "short", "train_images": 12,
                "val_images": 12, "test_images": 12, "epochs": 1},
        "cuda": {"id": "cuda", "dataset_profile": "extended", "train_images": 240,
                 "val_images": 12, "test_images": 12, "epochs": 20},
    }
    monkeypatch.setattr(
        "smartrain.services.learn.course_contracts.get_execution_profile",
        lambda *, device, profile: profiles[profile],
    )
    manifest_path = tmp_path / "dataset" / "dataset_manifest.json"
    manifest_path.parent.mkdir()
    args_path = tmp_path / "runs" / "detect" / "train" / "args.yaml"
    args_path.parent.mkdir(parents=True)
    condition = {
        "kind": "learn_execution_profile_contract",
        "dataset_manifest": "dataset/dataset_manifest.json",
        "args_path": "runs/detect/train/args.yaml",
    }

    manifest_path.write_text(json.dumps({
        "profile": "short", "split_counts": {"train": 12, "val": 12, "test": 12},
    }), encoding="utf-8")
    args_path.write_text(yaml.safe_dump({"epochs": 1, "device": "cpu"}), encoding="utf-8")
    cpu_context = {"learn_execution": {"id": "cpu", "device": "cpu", "epochs": 1}}
    assert _evaluate_static(condition, tmp_path, cpu_context)[0]

    manifest_path.write_text(json.dumps({
        "profile": "extended", "split_counts": {"train": 240, "val": 12, "test": 12},
    }), encoding="utf-8")
    args_path.write_text(yaml.safe_dump({"epochs": 20, "device": 0}), encoding="utf-8")
    cuda_context = {"learn_execution": {"id": "cuda", "device": "0", "epochs": 20}}
    ok, detail = _evaluate_static(condition, tmp_path, cuda_context)
    assert ok and "кадров train — 240" in detail, detail

    args_path.write_text(yaml.safe_dump({"epochs": 1, "device": 0}), encoding="utf-8")
    ok, detail = _evaluate_static(condition, tmp_path, cuda_context)
    assert not ok and "epochs=1" in detail and "cuda" in detail


def test_file_and_yaml_and_dataset_kinds(tmp_path) -> None:
    ds = write_yolo_split_dataset(tmp_path, name="dataset")
    # reuse check ids by writing matching layout and calling low-level evaluate via dedicated tiny checks
    # Use project_review / dataset_valid through temporary monkeypatched catalog is heavy;
    # instead assert demo dataset validity helpers via check kinds that read paths from checks.toml
    project = tmp_path / "proj"
    project.mkdir()
    # Move dataset into project
    import shutil

    shutil.copytree(ds, project / "dataset")
    yaml_path = project / "dataset" / "data.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    config["path"] = str((project / "dataset").resolve())
    yaml_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    from smartrain.services.learn.checking import _evaluate_static

    ok, detail = _evaluate_static({"kind": "dataset_config_valid", "path": "dataset/data.yaml",
                                   "expected_names": ["helmet", "vest"],
                                   "required_splits": ["train", "val", "test"]}, project, {})
    assert ok, detail


@pytest.mark.parametrize(
    ("row", "ok", "reason"),
    [
        ("", False, "нет строки класса 1"),
        ("0 0.5625 0.4414 0.2031 0.2266", False, "нет строки класса 1"),
        ("1 72 56.5 26 29", False, "долями"),
        ("1 0.4609 0.4414 0.2031 0.2266", False, "x_center"),
        ("1 0.5625 0.4414 0.2031", False, "пять чисел"),
        ("1 0.5625 0.4414 0.2031 0.2266", True, "совпадает"),
        ("0 0.1 0.1 0.1 0.1\n1 0.5625 0.4414 0.2031 0.2266", True, "совпадает"),
    ],
)
def test_yolo_label_row_checks_each_coordinate_with_tolerance(tmp_path, row, ok, reason) -> None:
    from smartrain.services.learn.checking import _evaluate_static

    (tmp_path / "label.txt").write_text(row + "\n", encoding="utf-8")
    check = {"kind": "yolo_label_row", "path": "label.txt", "class_id": 1,
             "box_px": [59, 42, 85, 71], "image_size": 128, "tolerance": 0.003}
    passed, detail = _evaluate_static(check, tmp_path, {})
    assert passed is ok
    assert reason in detail


def test_dataset_config_without_optional_path_uses_yaml_directory(tmp_path) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    dataset = project / "datasets" / "prepared"
    for split in ("train", "val", "test"):
        images = dataset / split / "images"
        labels = dataset / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        (images / f"{split}.jpg").write_bytes(b"image")
        (labels / f"{split}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (dataset / "data.yaml").write_text(
        "train: train/images\nval: val/images\ntest: test/images\nnc: 1\nnames: [object]\n",
        encoding="utf-8",
    )

    ok, detail = ch._dataset_config_valid(project, {"path": "datasets/prepared/data.yaml"})

    assert ok is True
    assert "3 image/label pairs" in detail


def test_capstone_readme_requires_filled_sections(tmp_path) -> None:
    from smartrain.services.learn.checking import _validate_readme

    project = tmp_path / "project"
    project.mkdir()
    check = {
        "readme": "README.md", "min_readme_chars": 250,
        "readme_sections": ["Цель проекта", "Данные и разметка", "Параметры обучения", "Результаты", "Ограничения"],
    }
    (project / "README.md").write_text("## Цель проекта\n[Заполните этот раздел]\n", encoding="utf-8")
    assert _validate_readme(project, check)[0] is False
    paragraphs = {
        "Цель проекта": "Исследую поиск дефектов на изображениях упаковки для первичной сортировки оператором.",
        "Данные и разметка": "В наборе три раздельные части train, val и test; два класса размечены рамками YOLO.",
        "Параметры обучения": "Использовалась модель yolo11n, imgsz 64, одна эпоха и CPU для воспроизводимого smoke.",
        "Результаты": "Checkpoint сохранён в runs/detect/capstone/weights/best.pt; метрики относятся только к demo.",
        "Ограничения": "Синтетический набор не отражает реальное производство; нужны новые данные и отдельные испытания.",
    }
    content = "\n\n".join(f"## {title}\n{body}" for title, body in paragraphs.items())
    (project / "README.md").write_text(content, encoding="utf-8")
    assert _validate_readme(project, check)[0] is True


def test_capstone_experiment_contract_matches_readme_to_run_artifacts(tmp_path) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    run = project / "runs" / "detect" / "capstone"
    (run / "weights").mkdir(parents=True)
    (run / "args.yaml").write_text("imgsz: 64\nepochs: 2\n", encoding="utf-8")
    (run / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.55\n2,0.65\n", encoding="utf-8")
    (run / "weights" / "best.pt").write_bytes(b"fixture checkpoint")
    readme = project / "README.md"
    readme.write_text(
        """# Итог

```yaml
experiment:
  run: runs/detect/capstone
  imgsz: 64
  epochs: 2
  weights: runs/detect/capstone/weights/best.pt
  metric:
    name: metrics/mAP50(B)
    source: runs/detect/capstone/results.csv:last
    value: 0.6502
```
""",
        encoding="utf-8",
    )
    check = {
        "kind": "capstone_experiment_contract", "readme": "README.md",
        "run": "runs/detect/capstone", "weights": "runs/detect/capstone/weights/best.pt",
        "metrics_source": "runs/detect/capstone/results.csv:last", "metric_abs_tolerance": 0.0005,
    }

    ok, detail = ch._evaluate_static(check, project, {})

    assert ok is True
    assert "args.yaml" in detail and "results.csv" in detail
    original = readme.read_text(encoding="utf-8")
    readme.write_text(original.replace("metrics/mAP50(B)", "epoch").replace("0.6502", "2"), encoding="utf-8")
    assert not ch._evaluate_static(check, project, {})[0]
    readme.write_text(original.replace("0.6502", "0.60"), encoding="utf-8")
    ok, detail = ch._evaluate_static(check, project, {})
    assert ok is False
    assert "последняя строка" in detail
    readme.write_text(readme.read_text(encoding="utf-8").replace("0.60", "0.65"), encoding="utf-8")
    readme.write_text(readme.read_text(encoding="utf-8").replace("imgsz: 64", "imgsz: 128"), encoding="utf-8")
    ok, detail = ch._evaluate_static(check, project, {})
    assert ok is False
    assert "args.yaml" in detail


def test_capstone_experiment_contract_rejects_external_run_paths(tmp_path) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text(
        """```yaml
experiment:
  run: ../other-attempt/runs
```
""",
        encoding="utf-8",
    )
    ok, detail = ch._evaluate_static(
        {"kind": "capstone_experiment_contract", "readme": "README.md"}, project, {},
    )
    assert ok is False
    assert "внешние пути" in detail


def test_stdout_contains_kind(tmp_path) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / "main.py").write_text("print('hello-learn')\n", encoding="utf-8")
    # inject a synthetic check by writing expected using an existing stdout check script name
    # Use function_returns via a custom local evaluation: call dataset_valid through ult path
    from smartrain.services.learn import checking as ch

    ok, detail = ch._evaluate_static(
        {"kind": "stdout_contains", "expected": "hello"},
        project,
        {"stdout": "hello-learn"},
    )
    assert ok is True


def test_torch_checkpoint_check_requires_a_real_serialized_checkpoint(tmp_path) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    weights = project / "runs" / "detect" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"not a model" * 256)
    check = {"kind": "torch_checkpoint_valid", "pattern": "runs/**/best.pt"}
    assert ch._evaluate_static(check, project, {})[0] is False

    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("best/data.pkl", b"pytorch-checkpoint")
        archive.writestr("best/data/0", b"tensor" * 512)
    assert ch._evaluate_static(check, project, {})[0] is False


def test_check_copy_rebases_internal_absolute_dataset_paths_and_rejects_external(tmp_path) -> None:
    from smartrain.services.learn.checking import _rebase_project_paths

    source = tmp_path / "source"
    copy = tmp_path / "result" / "project"
    dataset = source / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "train" / "images").mkdir(parents=True)
    copy.mkdir(parents=True)
    (copy / "dataset").mkdir()
    source_yaml = dataset / "data.yaml"
    yaml_content = {
        "path": str(dataset.resolve()),
        "train": str((dataset / "train" / "images").resolve()),
        "val": "val/images",
    }
    source_yaml.write_text(yaml.safe_dump(yaml_content), encoding="utf-8")
    copy_yaml = copy / "dataset" / "data.yaml"
    copy_yaml.write_text(source_yaml.read_text(encoding="utf-8"), encoding="utf-8")
    _rebase_project_paths(source, copy)
    rebased = yaml.safe_load(copy_yaml.read_text(encoding="utf-8"))
    assert rebased["path"] == (copy / "dataset").resolve().as_posix()
    assert rebased["train"] == (copy / "dataset" / "train" / "images").resolve().as_posix()
    assert rebased["val"] == "val/images"

    copy_yaml.write_text(yaml.safe_dump({"path": str(tmp_path / "outside")}), encoding="utf-8")
    with pytest.raises(ValueError, match="за пределы проекта"):
        _rebase_project_paths(source, copy)


def test_json_path_exists(tmp_path) -> None:
    project = tmp_path / "p"
    project.mkdir()
    info = {"learn_demo": {"classes": {"helmet": 0}}}
    path = project / "raw_data" / "datasets_info.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(info), encoding="utf-8")
    from smartrain.services.learn import checking as ch

    ok, _ = ch._evaluate_static(
        {"kind": "json_path_exists", "path": "raw_data/datasets_info.json", "json_path": "learn_demo"},
        project,
        {},
    )
    assert ok is True


def test_stdout_marker_does_not_pass_when_process_exits_nonzero(tmp_path, monkeypatch) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    project.mkdir()
    script = project / "bad.py"
    script.write_text("print('PASS')\nraise SystemExit(7)\n", encoding="utf-8")
    check = {"synthetic_stdout": {"kind": "stdout_contains", "script": "bad.py",
                                  "expected": "PASS", "timeout_sec": 2}}
    monkeypatch.setattr(ch, "load_checks", lambda: check)
    result = ch.check_task("synthetic_stdout", project, device="cpu")
    assert result["ok"] is False
    assert result["exit_code"] == 7


def test_empty_check_run_cannot_reuse_previous_artifacts(tmp_path, monkeypatch) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    stale_weights = project / "runs" / "detect" / "learn_train" / "weights" / "best.pt"
    stale_weights.parent.mkdir(parents=True)
    stale_weights.write_bytes(b"old checkpoint from the practice run")
    (project / "train.py").write_text("print('TRAIN_OK')\n", encoding="utf-8")

    check = {
        "synthetic_fresh_output": {
            "kind": "script_and_artifacts",
            "script": "train.py",
            "expect_files": ["runs/detect/learn_train/weights/best.pt"],
        },
    }
    monkeypatch.setattr(ch, "load_checks", lambda: check)
    result_dir = tmp_path / "result"
    result = ch.check_task(
        "synthetic_fresh_output",
        project,
        device="cpu",
        workdir=result_dir,
        record_workdir=True,
        clean_paths=["runs"],
    )

    assert result["exit_code"] == 0
    assert result["ok"] is False
    assert "best.pt" in result["detail"]
    assert not (result_dir / "project" / "runs").exists()
    assert stale_weights.read_bytes() == b"old checkpoint from the practice run"


@pytest.mark.parametrize("source", [
    "raise SystemExit(17)\ndef target(): return 1\n",
    "import time\ndef target(): time.sleep(30)\n",
])
def test_function_checks_are_isolated_and_time_limited(tmp_path, monkeypatch, source) -> None:
    from smartrain.services.learn import checking as ch

    project = tmp_path / "project"
    project.mkdir()
    (project / "student.py").write_text(source, encoding="utf-8")
    check = {"synthetic_function": {"kind": "function_returns", "script": "student.py",
                                    "function": "target", "args": [], "expected": 1,
                                    "timeout_sec": 1}}
    monkeypatch.setattr(ch, "load_checks", lambda: check)
    result = ch.check_task("synthetic_function", project, device="cpu")
    assert result["ok"] is False
    assert project.joinpath("student.py").read_text(encoding="utf-8") == source
