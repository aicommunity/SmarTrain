import json
import threading
from http.client import HTTPConnection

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
    finally:
        httpd.shutdown()
