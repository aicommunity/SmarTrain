import runpy
from pathlib import Path

import pytest

from smartrain.services.learn.workspace import LearningWorkspace
from smartrain.workflows.learn import learn_cli

pytestmark = [pytest.mark.learn, pytest.mark.learn_slow]


def test_ult_02_train_cpu(tmp_path) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["start", "ult_02_train", "--root", str(root)])
    workspace = LearningWorkspace(root)
    solution = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"]["ult_02_train"]
    code = workspace.read_code("ult_02_train", "operator", "solution.py")
    workspace.save_code("ult_02_train", solution, code["sha256"], "operator", "solution.py")
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["check", "--device", "cpu", "--root", str(root)])
    assert exc.value.code == 0
    assert workspace.unit_view("ult_02_train")["phase"] == "transfer"
