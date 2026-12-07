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
    finally:
        httpd.shutdown()
