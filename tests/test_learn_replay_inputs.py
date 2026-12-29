"""Replay sources for all transfer lessons. Tiny model stand-ins exercise file binding, not ML."""

from __future__ import annotations

import json
import shutil
import uuid

import pytest

from smartrain.services.datasets.dataset_hash import calculate_dataset_hash
from smartrain.services.learn import replay_inputs as inputs
from smartrain.services.learn.catalog import load_catalog
from smartrain.services.learn.credits import digest
from smartrain.services.learn.demo_dataset import GENERATOR_VERSION, write_yolo_split_dataset
from smartrain.services.learn.execution_profile import profile_id_for_device
from smartrain.services.learn.training_inputs import prepare_dataset, remember_run
from smartrain.services.learn.workspace import LearningError, LearningWorkspace, _copy_starter

pytestmark = pytest.mark.learn
PAIRS = sorted(uid for uid, unit in load_catalog()[1].items() if unit.get("transfer_task"))
LABEL = "dataset/test/labels/test_8.txt"
BEST = "runs/detect/learn_train/weights/best.pt"
WEIGHTS = {
    "ult_03_val": "runs/detect/learn_val/validation_report.json",
    "ult_04_predict": "runs/detect/learn_predict_comparison/prediction_report.json",
    "ult_05_export": "runs/detect/learn_export/parity_report.json",
}


def _put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    base = tmp_path_factory.mktemp("demo")
    return {p: write_yolo_split_dataset(base, name=p, profile=p) for p in ("cpu", "cpu_train")}


def _training_runs(root, uid, dataset):
    proof, chosen = {}, {}
    for size in ([64, 96] if uid == "st_05_analyze" else [64]):
        rel = f"runs/learn_demo/run_{size}"
        run = root / rel
        _put(run / "training_metadata.json", {
            "status": {"training": {"success": True}},
            "training_info": {"dataset": {"name": "learn_demo", "hash": calculate_dataset_hash(dataset)}},
        })
        _put(run / "train-ultralytics/args.yaml", {"imgsz": size})
        _put(run / "train-ultralytics/results.csv", f"epoch,imgsz\n1,{size}\n")
        _put(run / "models/best.pt", f"model {size}")
        _put(run / "tests/test_metrics.csv", "old test")
        remember_run(run, prepare_dataset(dataset))
        chosen[f"imgsz_{size}"] = rel
        proof[f"imgsz_{size}"] = dict(run_id=rel, sha256=digest(run / "learn-input.json"))
    _put(root / "runs/learn_demo/other/training_metadata.json", {})
    if uid == "st_05_analyze":
        _put(root / "analytics/comparison_runs.json", chosen)
    else:
        _put(root / "tested_run.json", {"run_id": chosen["imgsz_64"]})
    return proof


def _archive(ws, datasets, uid, attempt, phase, *, selected=False):
    unit = ws.get_unit(uid)
    task = unit["task" if phase == "practice" else "transfer_task"]
    profile = profile_id_for_device("cpu", uid)
    jid = uuid.uuid4().hex
    root = ws.state_dir / "results" / jid[:8] / "p"
    _copy_starter(unit["starter"], root)
    project = unit["project"]
    target = project.get("default_by_phase", {}).get("transfer", project["default_file"])
    if unit.get("programming"):
        _put(root / "solution.py", f"# My own {phase} code")
    if uid == "ult_01_dataset":
        data = root / "dataset/data.yaml"
        _put(data, data.read_text(encoding="utf-8").replace("REPLACE_ME", ".").replace("broken/images", "val/images"))
        if phase == "transfer":
            with (root / LABEL).open("a", encoding="utf-8") as label:
                label.write("1 0.7422 0.6133 0.1719 0.1953\n")
    elif phase == "transfer":
        with (root / target).open("a", encoding="utf-8") as file:
            file.write("\n# learner's completed second answer\n")
    if uid in {"ult_02_train", *WEIGHTS, "lab_02_knobs"}:
        shutil.copytree(datasets[profile], root / "dataset")
    if uid in WEIGHTS:
        if selected:
            weight = "inputs/checkpoint.pt"
            path = _put(root / weight, "selected")
            _put(root / "inputs/checkpoint.json", dict(generator_version=GENERATOR_VERSION, sha256=digest(path),
                                                       attempt_id="from-train", job_id=uuid.uuid4().hex))
        else:
            weight = BEST
            path = _put(root / weight, f"{uid}:{phase}")
        _put(root / WEIGHTS[uid], dict(checkpoint=weight, checkpoint_sha256=digest(path), weights_sha256=digest(path)))
    pair = None
    if uid in {"st_03_merge", "st_04_train_cli", "st_05_analyze", "st_06_test_registry"}:
        ds = root / "raw_data/learn_demo"
        shutil.copytree(datasets[profile], ds)
        if uid in {"st_05_analyze", "st_06_test_registry"}:
            (ds / "data.yaml").write_text("train: train/images\nval: val/images\n", encoding="utf-8")
            pair = _training_runs(root, uid, ds)
    fingerprint = ws._source_fingerprint(root, unit)
    job = dict(job_id=jid, attempt_id=attempt, track="operator", unit_id=uid, task_id=task, phase=phase,
               input_fingerprint=fingerprint, unit_version=unit["version"], check_version=ws.checks[task]["version"],
               execution_profile=profile, analysis_pair=pair, ok=True, status=0, exit_code=0, skipped=False, stale=False)
    _put(root.parent / "job.json", job)
    _put(root / "learn-result.json", {
        **job, "exercise_version": unit["version"], "observations": job,
        "inputs": dict(source_fingerprint=fingerprint, replay_files=inputs.snapshot_manifest(root, unit)),
        "artifacts": ws._exercise_artifacts(root, uid),
    })
    return dict(job_id=jid, version=job["check_version"], unit_version=unit["version"],
                fingerprint=fingerprint, source_attempt=attempt, source="current")


def _root(ws, entry):
    return ws.state_dir / "results" / entry["job_id"][:8] / "p"


@pytest.fixture(scope="module", params=PAIRS)
def passed_pair(request, tmp_path_factory, datasets):
    uid = request.param
    ws = LearningWorkspace(tmp_path_factory.mktemp("pair"))
    attempt = f"operator:{uid}:attempt-1"
    earned = {p: _archive(ws, datasets, uid, attempt, p) for p in ("practice", "transfer")}
    return ws, ws.get_unit(uid), "operator", attempt, earned


@pytest.mark.parametrize("phase", ["practice", "transfer"])
@pytest.mark.parametrize("mode", ["starter", "solution"])
def test_replay_matrix(passed_pair, phase, mode):
    ws, unit, track, attempt, earned = passed_pair
    uid = unit["id"]
    before = ws.progress_path.read_bytes()
    dest = ws.root / f"{phase}-{mode}"
    args = (ws, unit, track, attempt, phase, earned)
    assert inputs.availability(*args)[mode] == ""
    inputs.prepare(*args, mode, dest)
    inputs.verify_prepared(dest, unit, profile_id_for_device("cpu", uid))
    project = unit["project"]
    target = project.get("default_by_phase", {}).get("transfer", project["default_file"])
    if mode == "solution":
        original = _root(ws, earned[phase])
        for name in project["editable_files"]:
            assert (dest / name).read_bytes() == (original / name).read_bytes()
        answer = (original / target).read_bytes()
        (dest / target).write_text("broken", encoding="utf-8")
        assert (original / target).read_bytes() == answer
    elif phase == "transfer":
        first = _root(ws, earned["practice"])
        assert (dest / target).read_bytes() == (first / target).read_bytes()
        assert (dest / target).read_bytes() != (_root(ws, earned["transfer"]) / target).read_bytes()
        if uid == "ult_01_dataset":
            assert (dest / "dataset/data.yaml").read_bytes() == (first / "dataset/data.yaml").read_bytes()
        if unit.get("programming"):
            assert (dest / "solution.py").read_bytes() == (first / "solution.py").read_bytes()
        if uid in WEIGHTS:
            assert (dest / "inputs/checkpoint.pt").read_bytes() == (first / BEST).read_bytes()
            assert not (dest / "runs").exists()
        if uid in {"st_05_analyze", "st_06_test_registry"}:
            assert sorted(p.name for p in (dest / "runs/learn_demo").iterdir()) == (
                ["run_64", "run_96"] if uid == "st_05_analyze" else ["run_64"])
            assert not list((dest / "runs").rglob("tests"))
            assert not (dest / "models").exists()
            assert not (dest / "analytics/runs_summary.csv").exists()
    else:
        if uid == "ult_01_dataset":
            assert "REPLACE_ME" in (dest / "dataset/data.yaml").read_text(encoding="utf-8")
        assert not (dest / "runs").exists()
    assert ws.progress_path.read_bytes() == before


def _arguments(tmp_path, datasets, uid="ult_03_val", **kwargs):
    ws = LearningWorkspace(tmp_path)
    attempt = f"operator:{uid}:attempt-1"
    earned = {p: _archive(ws, datasets, uid, attempt, p, **kwargs) for p in ("practice", "transfer")}
    return ws, ws.get_unit(uid), "operator", attempt, "transfer", earned


@pytest.mark.parametrize("change", ["wrong_phase", "attempt", "version", "stale", "skipped", "code", "photo", "weights"])
def test_untrusted_first_result_does_not_replace_the_second(tmp_path, datasets, change):
    args = _arguments(tmp_path, datasets)
    ws, _, _, _, _, earned = args
    src = _root(ws, earned["practice"])
    job = src.parent / "job.json"
    if change == "wrong_phase":
        earned["practice"] = earned["transfer"]  # these two checks have identical versions
    elif change == "attempt":
        earned["practice"]["source_attempt"] = "operator:ult_03_val:attempt-2"
    elif change == "version":
        earned["practice"]["original_versions"] = [5, 2]
    elif change in {"stale", "skipped"}:
        _put(job, {**json.loads(job.read_text(encoding="utf-8")), change: True})
    else:
        name = {"code": "solution.py", "photo": "dataset/val/images/val_0.jpg", "weights": BEST}[change]
        _put(src / name, "changed")
    options = inputs.availability(*args)
    assert options["starter"] and not options["solution"]
    with pytest.raises(LearningError):
        inputs.prepare(*args, "starter", tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_first_replay_as_explicit_alternative(tmp_path, datasets):
    args = _arguments(tmp_path, datasets)
    ws, unit, _, _, _, earned = args
    _root(ws, earned["practice"]).joinpath(BEST).unlink()
    assert inputs.availability(*args)["starter"]
    child = LearningWorkspace(ws.state_dir / "r" / "1234567890abcdef")
    entry = _archive(child, datasets, unit["id"], "1234567890abcdef", "practice", selected=True)
    earned["practice"] = dict(entry, source="replay", source_root=child.root)
    dest = tmp_path / "new"
    inputs.prepare(*args, "starter", dest)
    assert (dest / "inputs/checkpoint.pt").read_bytes() == b"selected"
    assert json.loads((dest / ".replay-inputs.json").read_text())["source_job_id"] == entry["job_id"]
    with pytest.raises(LearningError, match="профиль"):
        inputs.verify_prepared(dest, unit, "cuda")
    (dest / "inputs/checkpoint.pt").unlink()
    with pytest.raises(LearningError, match="checkpoint.pt"):
        inputs.verify_prepared(dest, unit, "cpu_train")


@pytest.mark.parametrize("uid", ["st_05_analyze", "st_06_test_registry"])
@pytest.mark.parametrize("what", ["learn-input.json", "train-ultralytics/args.yaml",
                                  "train-ultralytics/results.csv", "models/best.pt", "training_metadata.json"])
def test_mixed_training_run_blocked_before_and_after_preparation(tmp_path, datasets, uid, what):
    args = _arguments(tmp_path, datasets, uid)
    ws, unit, _, _, _, earned = args
    dest = tmp_path / "new"
    inputs.prepare(*args, "starter", dest)
    for folder in (dest, _root(ws, earned["practice"])):
        _put(folder / "runs/learn_demo/run_64" / what, "other")
    with pytest.raises(LearningError):
        inputs.verify_prepared(dest, unit, "cpu_train")
    assert inputs.availability(*args)["starter"]


@pytest.mark.parametrize("uid", ["st_05_analyze", "st_06_test_registry"])
def test_pinned_runs_require_explicit_new_experiment_when_incompatible(tmp_path, datasets, uid, monkeypatch):
    args = _arguments(tmp_path, datasets, uid)
    ws, unit, _, _, _, earned = args
    src = _root(ws, earned["practice"])
    patterns = [s for s in unit["project"]["input_patterns"] if s != "inputs/replay_runs.json"]
    old = dict(unit, project=dict(unit["project"], input_patterns=patterns))
    assert ws._source_fingerprint(src, old) == earned["practice"]["fingerprint"]
    dest = tmp_path / "new"
    inputs.prepare(*args, "starter", dest)
    assert not (src / "inputs/replay_runs.json").exists()
    sizes = [64, 96] if uid == "st_05_analyze" else [64]
    chosen = {size: dest / f"runs/learn_demo/run_{size}" for size in sizes}
    monkeypatch.delenv("SMART_TRAIN_FORCE_RETRAIN", raising=False)
    inputs.require_selected_runs(dest, chosen)
    with pytest.raises(ValueError, match="Обучение не начато"):
        inputs.require_selected_runs(dest, {})
    with pytest.raises(ValueError, match="Обучение не начато"):
        inputs.require_selected_runs(dest, {64: dest / "runs/learn_demo/other"})
    monkeypatch.setenv("SMART_TRAIN_FORCE_RETRAIN", "1")
    with pytest.raises(ValueError, match="Обучение не начато"):
        inputs.require_selected_runs(dest, chosen)
    if uid == "st_06_test_registry":
        path = chosen[64] / "training_metadata.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["status"]["testing"] = {"success": True}
        _put(path, meta)
        inputs.verify_prepared(dest, unit, "cpu_train")
        meta["training_info"]["dataset"]["hash"] = "substitute"
        _put(path, meta)
        with pytest.raises(LearningError, match="метаданные"):
            inputs.verify_prepared(dest, unit, "cpu_train")


def test_dataset_cannot_point_outside_replay(tmp_path, datasets):
    args = _arguments(tmp_path, datasets)
    dest = tmp_path / "new"
    inputs.prepare(*args, "starter", dest)
    _put(dest / "dataset/data.yaml", "path: ../../elsewhere\n")
    with pytest.raises(LearningError, match="data.yaml"):
        inputs.verify_prepared(dest, args[1], "cpu_train")


def test_old_report_does_not_supply_unauthenticated_source(tmp_path, datasets):
    args = _arguments(tmp_path, datasets, "st_01_workspace")
    ws, _, _, _, _, earned = args
    archive = _root(ws, earned["transfer"])
    path = archive / "learn-result.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    del report["inputs"]["replay_files"]
    _put(path, report)
    assert inputs.availability(*args) == {"starter": "", "solution": ""}
    _put(archive / "README.md", "substituted")
    assert inputs.availability(*args)["solution"]
    assert not inputs.availability(*args)["starter"]
    existing = tmp_path / "existing"
    original = _put(existing / "README.md", "user draft")
    with pytest.raises(LearningError):
        inputs.prepare(*args, "starter", existing)
    assert original.read_text() == "user draft"
    assert inputs.availability(ws, ws.get_unit("project_capstone"), *args[2:])["starter"]
