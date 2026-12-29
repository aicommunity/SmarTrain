import json

import pytest

from smartrain.workflows.learn import learn_cli

pytestmark = pytest.mark.learn


def test_learn_list_and_start(tmp_path, capsys) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["list", "--root", str(root)])
    out = capsys.readouterr().out
    assert "ult_01_dataset" in out
    learn_cli.main(["start", "ult_01_dataset", "--root", str(root)])
    project = root / "work" / "operator" / "ult_01_dataset"
    assert project.is_dir()
    assert (project / "lesson.md").is_file()


def test_learn_check_ult_01_rejects_unfixed_starter(tmp_path, capsys) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["start", "ult_01_dataset", "--root", str(root)])
    capsys.readouterr()
    project = root / "work" / "operator" / "ult_01_dataset"
    original = (project / "dataset" / "data.yaml").read_bytes()
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["check", "--device", "cpu", "--json", "--root", str(root)])
    assert exc.value.code == 1
    output = capsys.readouterr().out
    result, _ = json.JSONDecoder().raw_decode(output, output.index("{"))
    assert result["ok"] is False
    assert (project / "dataset" / "data.yaml").read_bytes() == original


@pytest.mark.parametrize("ok", [True, False])
def test_doctor_json_isolated_from_first_run_messages(tmp_path, capsys, monkeypatch, ok):
    def report(self, *, prefetch):
        print("Creating new Ultralytics Settings")
        return {"ok": ok, "prefetch": prefetch}

    monkeypatch.setattr(learn_cli.LearningWorkspace, "doctor", report)
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["doctor", "--json", "--prefetch", "--root", str(tmp_path / "learn")])
    assert exc.value.code == (0 if ok else 2)
    output = capsys.readouterr()
    assert json.loads(output.out) == {"ok": ok, "prefetch": True}
    assert "Creating new Ultralytics Settings" in output.err


def test_learn_doctor_json(tmp_path, capsys) -> None:
    root = tmp_path / "learn"
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["doctor", "--json", "--root", str(root)])
    assert exc.value.code in (0, 2)
    data = json.loads(capsys.readouterr().out)
    assert "device" in data
    assert "catalog_problems" in data
    assert data["models"][0]["name"] == "yolo11n.pt"
    assert data["models"][0]["available"] is False


def test_cli_exposes_fixed_yolo_info_demo(tmp_path, monkeypatch, capsys) -> None:
    report = {
        "demo_id": "yolo_info", "model": "yolo11n.pt", "source_checkpoint": "yolo11n.pt",
        "task": "detect", "class_count": 80, "layers": 23, "parameters": 2_624_000,
        "source": {"version": "ultralytics-assets-v8.3.0", "license": "AGPL-3.0"},
        "names": {"0": "person"},
    }
    monkeypatch.setattr("smartrain.services.learn.workspace.LearningWorkspace.available_demos",
                        lambda _self, _unit: [{"id": "yolo_info", "ready": True}])
    monkeypatch.setattr("smartrain.services.learn.demo_worker.run_demo_process", lambda *_args, **_kwargs: report)
    learn_cli.main(["demo", "yolo_info", "--root", str(tmp_path / "learn")])
    output = capsys.readouterr().out
    assert "Модель: yolo11n.pt · задача: detect" in output
    assert "Классов: 80" in output
