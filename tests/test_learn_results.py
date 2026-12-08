from __future__ import annotations

import pytest

from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn


def test_result_previews_are_bounded_and_do_not_activate_html(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    job_id = "a" * 32
    project = workspace.state_dir / "results" / job_id / "project"
    project.mkdir(parents=True)
    (project / "metrics.csv").write_text("epoch,map50\n" + "1,0.5\n" * 205, encoding="utf-8")
    (project / "report.html").write_text("<script>alert(1)</script>", encoding="utf-8")
    (project / "preview.png").write_bytes(b"not rendered by the test")
    service.jobs._jobs[job_id] = {
        "job_id": job_id, "unit_id": "ult_02_train", "track": "operator", "state": "passed",
        "result": {"result_path": str(project)},
    }

    entries = service._result_files(job_id)["files"]
    assert {item["kind"] for item in entries} >= {"table", "image", "file"}
    metrics = service._result_file(job_id, "metrics.csv")
    assert metrics["rows_shown"] == 200
    assert metrics["truncated"] is True
    html = service._result_file(job_id, "report.html")
    assert html["preview"] is False
    assert "не отображается" in html["message"]
    assert service._result_file(job_id, "preview.png")[0] == "image/png"
    with pytest.raises(LearningError):
        service._result_file(job_id, "../progress.json")
