from pathlib import Path

import pytest

from smartrain.services.learn.capstone import source
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def test_new_project_does_not_train_when_checked(tmp_path: Path):
    w = LearningWorkspace(tmp_path)
    root = w.create_project("project_capstone")
    assert w.read_code("project_capstone")["relative_path"] == "train_capstone.py"
    assert "import" not in (root / "train_capstone.py").read_text()
    result = w.run_check(unit_id="project_capstone")
    assert not result["ok"] and "полный запуск" in result["detail"]
    assert not (root / "runs").exists()
    with pytest.raises(ValueError):
        source(w, "foreign", "bad", None)


def test_require_test_image_and_finite_metrics(tmp_path):
    from PIL import Image

    from smartrain.services.learn.capstone import prediction_example
    from smartrain.services.learn.model_validation import check_metrics

    images = tmp_path / "dataset/test/images"
    results = tmp_path / "runs/detect/predict"
    for folder in (images, results):
        folder.mkdir(parents=True)
    img = Image.new("RGB", (32, 32))
    img.save(images / "test_1.png")
    img.save(results / "val_batch0.jpg")
    assert prediction_example(tmp_path) is None
    img.save(results / "test_1.jpg")
    assert prediction_example(tmp_path) == "runs/detect/predict/test_1.jpg"
    for wrong in [-0.0001, float("nan"), True, "0"]:
        with pytest.raises(ValueError):
            check_metrics({"metrics": {"map50": wrong}, "per_class": []}, {"map50": 0.0}, [])


def test_debug_never_invokes_training_and_can_resume_after_analysis_failure(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from smartrain.services.learn.project_worker import main

    calls = []

    class Model:
        def __init__(self, path):
            self.ckpt_path = path

        def train(self):
            calls.append("train")
            path = Path("runs/detect/capstone/weights/best.pt")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")

        def val(self):
            calls.append("val")

        def predict(self):
            calls.append("predict")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    methods = {k: getattr(Model, k) for k in ("__init__", "train", "val", "predict")}
    package = SimpleNamespace(YOLO=Model)
    monkeypatch.setitem(sys.modules, "ultralytics", package)
    folder = tmp_path / "p"
    folder.mkdir()
    monkeypatch.chdir(folder)
    for k, v in dict(MODE="full", START="base.pt", CHECKPOINT="runs/detect/capstone/weights/best.pt",
                     DEVICE="cpu", EPOCHS="3", BATCH="4", SEED="1").items():
        monkeypatch.setenv("LEARN_" + k, v)
    script = folder / "train_capstone.py"
    head = "from ultralytics import YOLO\n"
    script.write_text(head + "YOLO(START_WEIGHTS).train()\nraise ValueError('analysis')", encoding="utf-8")
    with pytest.raises(ValueError, match="analysis"):
        main()
    assert set(json.loads((tmp_path / "calls.json").read_bytes())) == {"train"}
    monkeypatch.setenv("LEARN_MODE", "analyze")
    monkeypatch.setenv("LEARN_CHECKPOINT", "inputs/best.pt")
    (folder / "inputs").mkdir()
    (folder / "inputs/best.pt").write_bytes(b"fixture")
    # Use a new class per process, as in the actual launcher.
    def reset():
        package.YOLO = type("YOLO", (), methods)

    reset()
    with pytest.raises(ValueError, match="без обучения"):
        main()
    reset()
    script.write_text(head + "m=YOLO('foreign.pt')\nm.val()", encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKPOINT"):
        main()
    reset()
    script.write_text(head + "m=YOLO(CHECKPOINT)\nm.val()\nm.predict()", encoding="utf-8")
    main()
    assert calls == ["train", "val", "predict"]


def test_full_then_debug_preserves_the_original_dataset_bytes(tmp_path, monkeypatch):
    import time

    from smartrain.services.learn import capstone
    from smartrain.services.learn.jobs import JobManager
    from smartrain.services.learn.run_session import RunSession
    from smartrain.services.learn.workspace import LearningError

    workspace = LearningWorkspace(tmp_path)
    manager = JobManager(workspace, RunSession())
    uid = "project_capstone"
    folder = workspace.create_project(uid)
    manifest = folder / "dataset/data.yaml"
    calls = []

    def capture(workspace, job, cancel, callback):
        calls.append((job["data_fingerprint"], manifest.read_bytes()))
        return {"ok": True, "exit_code": 0}

    def run(**options):
        job = manager.start("run", uid, "operator", device="cpu", **options)
        deadline = time.monotonic() + 15
        while job["state"] in {"queued", "running"}:
            assert time.monotonic() < deadline
            time.sleep(0.05)
            job = manager.get(job["job_id"])
        assert job["state"] == "passed", job["detail"]
        return job

    monkeypatch.setattr(capstone, "execute", capture)
    full = run(project_mode="full")

    def check_origin(workspace, attempt, source_id, data_hash):
        assert source_id == full["job_id"]
        if data_hash != full["data_fingerprint"]:
            raise ValueError("dataset changed")

    monkeypatch.setattr(capstone, "source", check_origin)
    run(project_mode="analyze", source_job_id=full["job_id"])
    assert len(calls) == 2 and calls[0] == calls[1]
    manifest.write_bytes(manifest.read_bytes() + b"# user edit")
    with pytest.raises(LearningError, match="dataset changed"):
        run(project_mode="analyze", source_job_id=full["job_id"])
    assert manifest.read_bytes().endswith(b"# user edit")
