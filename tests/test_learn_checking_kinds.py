import json

import pytest
import yaml

from smartrain.services.learn.checking import STATUS_OK, check_task
from smartrain.services.learn.demo_dataset import write_yolo_split_dataset

pytestmark = pytest.mark.learn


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
    (project / "README.md").write_text("x" * 100, encoding="utf-8")
    (project / "runs" / "detect" / "capstone" / "weights").mkdir(parents=True)
    (project / "runs" / "detect" / "capstone" / "weights" / "best.pt").write_bytes(b"pt")

    result = check_task("ult_01_dataset_transfer", project)
    # nc should be 2 in generated yaml
    assert result["status"] == STATUS_OK

    result2 = check_task("project_capstone_review", project)
    assert result2["ok"] is True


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
