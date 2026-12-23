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
