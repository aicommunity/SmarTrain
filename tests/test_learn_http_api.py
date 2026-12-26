import json
import threading
import time
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path

import pytest

from smartrain.services.learn.http_service import UI_STATIC_FILES, LearnHTTPServer, LearningService
from smartrain.services.learn.job_metrics import collect_metric_summaries
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


def test_parallel_imports_can_queue_before_the_server_accepts(tmp_path):
    """Reproduce a busy accept loop without sleeps or simultaneous browser jobs."""
    service = LearningService(LearningWorkspace(tmp_path))
    with LearnHTTPServer(("127.0.0.1", 0), service.handler()) as server, ExitStack() as stack:
        server.timeout = 3
        clients = []
        for module in sorted(name for name in UI_STATIC_FILES if name.endswith(".js")):
            conn = HTTPConnection(*server.server_address, timeout=5)
            stack.callback(conn.close)
            conn.request("GET", "/" + module)
            clients.append(conn)
        for _ in clients:
            server.handle_request()
        for conn in clients:
            with conn.getresponse() as response:
                assert response.status == 200 and response.read()


def test_http_catalog_and_auth(tmp_path) -> None:
    ws = LearningWorkspace(tmp_path / "learn")
    service = LearningService(ws)
    handler = service.handler()
    httpd = LearnHTTPServer(("127.0.0.1", 0), handler)
    httpd.expected_host = "127.0.0.1"
    httpd.origin = "http://127.0.0.1"
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        headers = {"Host": "127.0.0.1", "X-ST-Token": service.token, "Origin": httpd.origin}
        conn.request("GET", "/api/profile", headers={"Host": "127.0.0.1"})
        assert conn.getresponse().status == 403
        conn.request("GET", "/api/profile", headers=headers)
        assert json.load(conn.getresponse()) == {"profile": None}
        conn.request("POST", "/api/profile", "{}", headers={**headers, "Origin": "http://attacker.invalid"})
        assert conn.getresponse().status == 403
        for invalid in [{}, {"name": "  "}, {"name": 1}, {"name": "x"*81}, {"name": "А", "email": "oops"},
                        {"name": "А", "email": "a@b" + "c"*118}]:
            conn.request("POST", "/api/profile", json.dumps(invalid), headers=headers)
            assert conn.getresponse().status == 400
        profile = {"name": "Проверка", "email": "a@example.org"}
        conn.request("POST", "/api/profile", json.dumps({**profile, "name": " Проверка "}), headers=headers)
        assert json.load(conn.getresponse()) == {"profile": profile}
        conn.request("GET", "/api/profile", headers=headers)
        assert json.load(conn.getresponse()) == {"profile": profile}
        assert profile["email"] not in json.dumps(ws.public_progress())
        ws.reset_progress()
        assert LearningWorkspace(ws.root).learner_profile() == profile
        conn.request("GET", "/api/catalog", headers={"Host": "127.0.0.1", "X-ST-Token": "bad"})
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read().decode("utf-8"))["code"] == "token_invalid"

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/catalog", headers={"Host": "attacker.invalid", "X-ST-Token": service.token})
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read().decode("utf-8"))["code"] == "host_forbidden"

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/attempts/activate", body="{}", headers={
            "Host": "127.0.0.1", "X-ST-Token": service.token, "Origin": "http://attacker.invalid",
            "Content-Length": "2",
        })
        response = conn.getresponse()
        assert response.status == 403
        assert json.loads(response.read().decode("utf-8"))["code"] == "origin_forbidden"

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers={"Host": "127.0.0.1"})
        res = conn.getresponse()
        body = res.read().decode("utf-8")
        assert res.status == 200
        assert service.token in body

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics.js", headers={"Host": "127.0.0.1"})
        res = conn.getresponse()
        metrics_module = res.read().decode("utf-8")
        assert res.status == 200
        assert "createMetricsRenderer" in metrics_module

        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/editor.js", headers={"Host": "127.0.0.1"})
        res = conn.getresponse()
        editor_module = res.read().decode("utf-8")
        assert res.status == 200
        assert "createEditorController" in editor_module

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
        assert result["job_id"].startswith(result_path.name) and result_path.parent.name == "results"
        exercise_report = result_path / result["exercise_report"]
        assert exercise_report.is_file()
        result_files = service._result_files(result["job_id"])["files"]
        assert any(item["path"].endswith("learn-result.json") for item in result_files)
        assert not any(item["path"].endswith("job.json") for item in result_files)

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
    server = LearnHTTPServer(("127.0.0.1", 0), service.handler())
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
        assert invalid_status == 400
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


def test_http_cross_attempt_metric_comparison_is_explicit_and_checks_compatibility(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    project = workspace.create_project("ult_02_train", "operator")
    first_attempt = workspace.load_progress()["active_attempts"]["operator:ult_02_train"]
    second_attempt = workspace.new_attempt("ult_02_train", "operator")["attempt_id"]
    unit = workspace.get_unit("ult_02_train")
    for attempt in (first_attempt, second_attempt):
        project_path = workspace.project_dir("ult_02_train", "operator", attempt)
        image = project_path / "dataset" / "train" / "images" / "frame.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"same declared dataset input")
    project = workspace.project_dir("ult_02_train", "operator", first_attempt)
    input_fingerprint = workspace._data_fingerprint(project, unit)
    version = unit["version"]
    summaries = []
    for index, value in enumerate((0.4, 0.6), start=1):
        result = workspace.state_dir / "results" / f"cross-attempt-{index}" / "project"
        run = result / "runs" / "detect" / "learn_train"
        run.mkdir(parents=True)
        (run / "results.csv").write_text(
            "epoch,metrics/mAP50(B)\n1," + str(value) + "\n", encoding="utf-8",
        )
        (run / "args.yaml").write_text("imgsz: 64\nepochs: 1\n", encoding="utf-8")
        summaries.append(collect_metric_summaries(result, workspace.state_dir / "results"))
    base = {
        "kind": "run", "unit_id": "ult_02_train", "track": "operator", "unit_version": version,
        "data_fingerprint": input_fingerprint, "state": "passed", "result": {"stale": False},
        "metric_summaries": summaries[0],
    }
    first = {**base, "job_id": "cross-attempt-job-1", "attempt_id": first_attempt, "created_at": 10}
    second = {**base, "job_id": "cross-attempt-job-2", "attempt_id": second_attempt,
              "created_at": 20, "metric_summaries": summaries[1]}
    service.jobs._jobs[first["job_id"]] = first
    service.jobs._jobs[second["job_id"]] = second
    service.jobs._write(first)
    service.jobs._write(second)

    server = LearnHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def compare():
            conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request("GET", "/api/jobs/compare?job_id=cross-attempt-job-2&against=cross-attempt-job-1",
                         headers={"Host": "127.0.0.1", "X-ST-Token": service.token})
            response = conn.getresponse()
            return response.status, json.loads(response.read().decode("utf-8"))

        status, comparison = compare()
        assert status == 200
        assert comparison["status"] == "comparable"
        metric = comparison["runs"][0]["metrics"]["metrics/mAP50(B)"]
        assert metric["previous"] == 0.4 and metric["current"] == 0.6

        second["data_fingerprint"] = "changed-data"
        service.jobs._write(second)
        status, comparison = compare()
        assert status == 200
        assert comparison["status"] == "unavailable"
        assert "данные попыток различаются" in comparison["reason"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_every_ui_module_the_page_imports_is_served() -> None:
    """A module missing from the static whitelist breaks the whole page with a 404 (E5)."""
    import re

    from smartrain.services.learn.http_service import UI_STATIC_FILES

    ui_dir = Path(__file__).resolve().parents[1] / "smartrain" / "learn_ui"
    pending, imported = ["app.js"], set()
    while pending:
        name = pending.pop()
        if name in imported:
            continue
        imported.add(name)
        source = (ui_dir / name).read_text(encoding="utf-8")
        pending.extend(re.findall(r'import\s+(?:[^"\']+\s+from\s+)?["\']\./([\w.-]+\.js)["\']', source))
    assert imported <= UI_STATIC_FILES, sorted(imported - UI_STATIC_FILES)
    shipped = {path.name for path in ui_dir.iterdir() if path.suffix in {".js", ".css"}}
    assert UI_STATIC_FILES == shipped, sorted(UI_STATIC_FILES ^ shipped)
