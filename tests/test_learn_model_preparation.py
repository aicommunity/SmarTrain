"""Lessons that fine-tune a pretrained model say so, and the learner can prepare it before running."""
from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

from smartrain.core.training import managed_model_resolver as resolver
from smartrain.services.learn import catalog
from smartrain.services.learn.http_service import LearnHTTPServer, LearningService
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn

TRAINING_UNITS = {"ult_02_train", "ult_03_val", "ult_04_predict", "ult_05_export", "st_04_train_cli",
                  "st_05_analyze", "st_06_test_registry", "lab_02_knobs", "project_capstone",
                  "real_02_train", "own_02_compare"}


@pytest.fixture
def no_local_model(monkeypatch):
    monkeypatch.setattr(resolver, "managed_runtime_model", lambda _name: None)
    monkeypatch.setattr(resolver, "verified_cached_model", lambda _name, _root=None: None)


def test_every_lesson_that_loads_yolo11n_declares_it() -> None:
    _, units = catalog.load_catalog()
    declared = {unit_id for unit_id, unit in units.items() if "yolo11n.pt" in (unit.get("requires_models") or [])}
    assert declared == TRAINING_UNITS
    assert catalog.validate_catalog_integrity() == []


def test_catalog_rejects_an_undeclared_or_unknown_model() -> None:
    _, units = catalog.load_catalog()
    undeclared = dict(units["ult_02_train"], requires_models=[])
    unknown = dict(units["ult_02_train"], requires_models=["yolo11n.pt", "yolo99.pt"])
    assert catalog._model_requirement_problems(undeclared, resolver.PINNED_MODELS) == [
        "ult_02_train: starter loads yolo11n.pt; declare it in requires_models"]
    assert catalog._model_requirement_problems(unknown, resolver.PINNED_MODELS) == [
        "ult_02_train: requires_models names an unknown model yolo99.pt"]


def test_unit_view_reports_a_missing_model_with_its_size(tmp_path, no_local_model) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    models = workspace.unit_view("ult_02_train", "operator")["models"]
    assert models == [{"name": "yolo11n.pt", "ready": False, "source": None,
                       "size_bytes": resolver.PINNED_MODELS["yolo11n.pt"]["size"], "license": "AGPL-3.0"}]
    assert workspace.unit_view("ult_01_dataset", "operator")["models"] == []


def test_unit_view_reports_a_prepared_model_from_the_learn_cache(tmp_path, monkeypatch) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    cached = tmp_path / "learn" / ".smartrain-learn" / "assets" / "models" / "yolo11n.pt"
    monkeypatch.setattr(resolver, "managed_runtime_model", lambda _name: None)
    monkeypatch.setattr(resolver, "verified_cached_model",
                        lambda name, root=None: cached if Path(root) == workspace.root else None)
    [model] = workspace.unit_view("ult_02_train", "operator")["models"]
    assert model["ready"] is True and model["source"] == "learn-cache"


def test_prepare_model_downloads_into_the_learn_root_and_explains_failures(tmp_path, monkeypatch) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    calls = []
    monkeypatch.setattr(resolver, "prefetch_learn_model", lambda name, root: calls.append((name, root)))
    assert workspace.prepare_model("yolo11n.pt") == {"name": "yolo11n.pt", "ready": True, "source": "learn-cache"}
    assert calls == [("yolo11n.pt", workspace.root)]

    with pytest.raises(LearningError, match="не входит в курс"):
        workspace.prepare_model("../../evil.pt")

    def offline(_name, _root):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr(resolver, "prefetch_learn_model", offline)
    with pytest.raises(LearningError, match="нет подключения к интернету"):
        workspace.prepare_model("yolo11n.pt")


def test_http_prepare_model_endpoint(tmp_path, monkeypatch) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    monkeypatch.setattr(resolver, "prefetch_learn_model", lambda name, root: None)
    service = LearningService(workspace)
    server = LearnHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def post(body):
            conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request("POST", "/api/models/prepare", body=json.dumps(body), headers={
                "Host": "127.0.0.1", "Origin": "http://127.0.0.1", "X-ST-Token": service.token,
                "Content-Type": "application/json",
            })
            response = conn.getresponse()
            return response.status, json.loads(response.read().decode("utf-8"))

        assert post({"name": "yolo11n.pt"}) == (200, {"name": "yolo11n.pt", "ready": True, "source": "learn-cache"})
        status, payload = post({"name": "other.pt"})
        assert status == 400 and "не входит в курс" in payload["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
