import json
import threading
import time
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def test_http_catalog_and_auth(tmp_path) -> None:
    ws = LearningWorkspace(tmp_path / "learn")
    service = LearningService(ws)
    from http.server import ThreadingHTTPServer

    handler = service.handler()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.expected_host = "127.0.0.1"
    httpd.origin = "http://127.0.0.1"
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/catalog", headers={"Host": "127.0.0.1", "X-ST-Token": "bad"})
        assert conn.getresponse().status == 403

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers={"Host": "127.0.0.1"})
        res = conn.getresponse()
        body = res.read().decode("utf-8")
        assert res.status == 200
        assert service.token in body

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET",
            "/api/catalog",
            headers={"Host": "127.0.0.1", "X-ST-Token": service.token},
        )
        res = conn.getresponse()
        payload = json.loads(res.read().decode("utf-8"))
        assert res.status == 200
        assert len(payload["units"]) >= 10

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET",
            "/course-assets/illustrations/bbox_normalization.svg",
            headers={"Host": "127.0.0.1"},
        )
        res = conn.getresponse()
        svg = res.read().decode("utf-8")
        assert res.status == 200
        assert res.getheader("Content-Type") == "image/svg+xml"
        assert "<svg" in svg

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET",
            "/course-assets/%2e%2e/catalog.toml",
            headers={"Host": "127.0.0.1"},
        )
        res = conn.getresponse()
        res.read()
        assert res.status == 404

        for private_resource in (
            "/course-assets/checks.toml",
            "/course-assets/catalog.toml",
            "/course-assets/starters/ult_02_train/train.py",
            "/course-assets/illustrations/bbox_normalization.toml",
        ):
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", private_resource, headers={"Host": "127.0.0.1"})
            denied = conn.getresponse()
            denied.read()
            assert denied.status == 404, private_resource

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/track",
            body=json.dumps({"track": "engineer"}),
            headers={"Host": "127.0.0.1", "X-ST-Token": service.token, "Content-Type": "application/json"},
        )
        res = conn.getresponse()
        progress = json.loads(res.read().decode("utf-8"))
        assert res.status == 200
        assert progress["track"] == "engineer"
        assert set(progress["tracks"]) == {"operator", "engineer"}

        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request(
            "POST",
            "/api/check",
            body=json.dumps({
                "id": "ml_01_neural_networks", "track": "engineer",
                "task_id": "ml_01_neural_networks_practice",
                "answers": {"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                            "small_detail": "a", "inference": "a", "confidence": "b"},
            }),
            headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1",
                     "X-ST-Token": service.token, "Content-Type": "application/json"},
        )
        res = conn.getresponse()
        result = json.loads(res.read().decode("utf-8"))
        assert res.status == 200
        assert result["ok"] is True
        assert result["unit_id"] == "ml_01_neural_networks"
        assert result["track"] == "engineer"
        assert result["attempt_id"]
        assert result["job_id"]
        result_path = Path(result["result_path"])
        assert result_path.name == result["job_id"] and result_path.parent.name == "results"

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET", "/api/unit?id=ml_01_neural_networks&track=engineer",
            headers={"Host": "127.0.0.1", "X-ST-Token": service.token},
        )
        unit = json.loads(conn.getresponse().read().decode("utf-8"))
        assert unit["latest_job"]["job_id"] == result["job_id"]
        assert unit["latest_successful_check"]["job_id"] == result["job_id"]

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET", "/api/jobs?unit_id=ml_01_neural_networks&track=engineer&attempt_id="
            + result["attempt_id"],
            headers={"Host": "127.0.0.1", "X-ST-Token": service.token},
        )
        jobs = json.loads(conn.getresponse().read().decode("utf-8"))["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == result["job_id"]

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST", "/api/new-attempt", body=json.dumps({"id": result["unit_id"], "track": "engineer"}),
            headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1", "X-ST-Token": service.token,
                     "Content-Type": "application/json"},
        )
        new_attempt = json.loads(conn.getresponse().read().decode("utf-8"))
        assert new_attempt["attempt_id"] != result["attempt_id"]

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET", f"/api/attempts?id={result['unit_id']}&track=engineer",
            headers={"Host": "127.0.0.1", "X-ST-Token": service.token},
        )
        attempts = json.loads(conn.getresponse().read().decode("utf-8"))
        assert attempts["active_attempt_id"] == new_attempt["attempt_id"]
        assert len(attempts["attempts"]) == 2
        first_record = next(item for item in attempts["attempts"] if item["id"] == result["attempt_id"])
        assert first_record["latest_successful_check"]["job_id"] == result["job_id"]

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST", "/api/attempts/activate",
            body=json.dumps({"id": result["unit_id"], "track": "engineer", "attempt_id": result["attempt_id"]}),
            headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1", "X-ST-Token": service.token,
                     "Content-Type": "application/json"},
        )
        activated = json.loads(conn.getresponse().read().decode("utf-8"))
        assert activated["attempt_id"] == result["attempt_id"]
        assert activated["unit"]["attempts"][0]["active"] is True
    finally:
        httpd.shutdown()


def test_http_yolo_info_demo_accepts_only_registered_demo_and_persists_result(tmp_path, monkeypatch) -> None:
    from smartrain.services.learn.demo_worker import RESULT_MARKER

    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    monkeypatch.setattr(workspace, "available_demos", lambda _unit: [{"id": "yolo_info", "ready": True}])
    report = {
        "schema_version": 1, "demo_id": "yolo_info", "model": "yolo11n.pt", "task": "detect",
        "class_count": 80, "names": {str(index): f"class_{index}" for index in range(80)},
        "source_checkpoint": "yolo11n.pt", "helmet_in_classes": False, "layers": 23, "parameters": 2_624_000,
    }
    service.run_session.start_argv = lambda *_args, **_kwargs: None
    service.run_session.status = lambda: {
        "running": False, "outcome": "success", "exit_code": 0,
        "log": RESULT_MARKER + json.dumps(report), "log_truncated": False,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def post(body):
            conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request("POST", "/api/jobs", body=json.dumps(body), headers={
                "Host": "127.0.0.1", "Origin": "http://127.0.0.1", "X-ST-Token": service.token,
                "Content-Type": "application/json",
            })
            response = conn.getresponse()
            return response.status, json.loads(response.read().decode("utf-8"))

        invalid_status, invalid = post({"kind": "demo", "id": "yolo_01_overview", "track": "operator",
                                        "demo_id": "arbitrary-command"})
        assert invalid_status == 409
        assert "не зарегистрирована" in invalid["error"]

        status, started = post({"kind": "demo", "id": "yolo_01_overview", "track": "operator",
                                "demo_id": "yolo_info"})
        assert status == 202
        deadline = time.monotonic() + 2
        job = service.jobs.get(started["job_id"])
        while job["state"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.01)
            job = service.jobs.get(started["job_id"])
        assert job["state"] == "passed"
        assert Path(job["result"]["result_path"], "demo_report.json").is_file()
        files = service._result_files(started["job_id"])
        assert any(item["path"] == "demo_report.json" for item in files["files"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
