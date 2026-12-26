"""Draft recovery must never modify the learner's source or mark a task as done."""

from pathlib import Path

import pytest

from smartrain.services.learn import drafts
from smartrain.services.learn.workspace import LearningConflict, LearningError, LearningWorkspace

pytestmark = pytest.mark.learn
UID = "real_02_train"


def _open(ws, path="answer.json", track="operator"):
    return drafts.open_file(ws, UID, track, path)


def _edit(info, content):
    return {"id": UID, "track": "operator", "path": info["relative_path"], "content": content,
            "editor_token": info["editor_token"],
            "expected_sha256": info.get("draft", {}).get("expected_sha256", info["sha256"])}


def test_draft_isolated_from_files_profiles_attempts_and_progress(tmp_path):
    ws = LearningWorkspace(tmp_path / "Оператор")
    ws.save_learner_profile({"name": "Ученик 1"})
    info = _open(ws)
    progress = ws.progress_path.read_bytes()
    source = Path(info["path"])
    edit = _edit(info, "пропуск на снимке 2")
    drafts.change(ws, edit, "draft")
    assert ws.progress_path.read_bytes() == progress
    assert source.read_bytes() == info["content"].encode("utf-8")
    assert "draft" not in _open(ws, "task.json")
    assert "draft" not in _open(ws, track="engineer")
    ws.save_learner_profile({"name": "Ученик 2"})
    assert "draft" not in _open(ws)
    with pytest.raises(LearningError, match="другом окне"):
        drafts.change(ws, edit, "save")
    ws.save_learner_profile({"name": "Ученик 1"})
    restored = _open(LearningWorkspace(ws.root), None)
    assert restored["relative_path"] == "answer.json"
    assert restored["draft"]["content"] == edit["content"]
    restored_edit = _edit(restored, edit["content"])
    ws.new_attempt(UID, "operator")
    assert "draft" not in _open(ws)
    for action in ("draft", "discard", "save", "branch"):
        with pytest.raises(LearningError, match="другом окне"):
            drafts.change(ws, restored_edit, action)
    ws.activate_attempt(UID, "operator", f"operator:{UID}:attempt-1")
    assert _open(ws)["draft"]["content"] == edit["content"]
    drafts.change(ws, restored_edit, "save")
    assert source.read_text(encoding="utf-8") == edit["content"]
    assert "draft" not in _open(ws)


def test_draft_revision_and_disk_hash_are_independent(tmp_path):
    ws = LearningWorkspace(tmp_path)
    info = _open(ws)
    source = Path(info["path"])
    stale = _edit(info, "из другого окна")
    drafts.change(ws, _edit(info, "восстановить"), "draft")
    for action in ("draft", "discard", "save"):
        with pytest.raises(LearningError, match="другом окне"):
            drafts.change(ws, stale, action)
    source.write_text("внешнее изменение", encoding="utf-8")
    restored = _open(ws)
    assert restored["draft"]["expected_sha256"] == info["sha256"] != restored["sha256"]
    edit = _edit(restored, "восстановить")
    with pytest.raises(LearningConflict):
        drafts.change(ws, edit, "save")
    with pytest.raises(LearningError, match="другом окне"):
        drafts.change(ws, {**edit, "expected_sha256": restored["sha256"]}, "save")
    assert _open(ws)["draft"]["content"] == "восстановить"
    drafts.change(ws, edit, "discard")
    assert "draft" not in _open(ws)
    assert source.read_text(encoding="utf-8") == "внешнее изменение"


def test_binding_rejects_mixed_paths_workspaces_and_broken_records(tmp_path):
    ws = LearningWorkspace(tmp_path / "first")
    other = LearningWorkspace(tmp_path / "second")
    edit = _edit(_open(ws), "один")
    _open(other)
    with pytest.raises(LearningError, match="другом окне"):
        drafts.change(other, edit, "draft")
    for path in ("task.json", "../answer.json", "report.json"):
        with pytest.raises(LearningError):
            drafts.change(ws, {**edit, "path": path}, "draft")
    drafts.change(ws, edit, "draft")
    stored, = (ws.state_dir / "drafts").glob("*.json")
    stored.write_text(stored.read_text("utf8").replace("один", "два"), encoding="utf-8")
    with pytest.raises(LearningError, match="повреждён"):
        _open(ws)
    assert "draft" not in _open(other)
