import json
import os
from pathlib import Path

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


def test_learn_check_ult_01(tmp_path) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["start", "ult_01_dataset", "--root", str(root)])
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["check", "--device", "cpu", "--json", "--root", str(root)])
    assert exc.value.code in (0, None)


def test_learn_doctor_json(tmp_path, capsys) -> None:
    root = tmp_path / "learn"
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["doctor", "--json", "--root", str(root)])
    assert exc.value.code in (0, 2)
    data = json.loads(capsys.readouterr().out)
    assert "device" in data
    assert "catalog_problems" in data
