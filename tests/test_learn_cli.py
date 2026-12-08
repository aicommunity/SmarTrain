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
