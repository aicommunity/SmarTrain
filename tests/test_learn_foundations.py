from __future__ import annotations

import pytest

from smartrain.services.learn.checking import STATUS_FAIL, STATUS_OK, check_task
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


@pytest.mark.parametrize(
    ("task_id", "answers"),
    [
        ("ml_01_neural_networks_practice", {"training": "a", "inference": "a", "confidence": "b"}),
        ("ml_01b_training_practice", {"epoch": "c", "val_role": "a", "overfit": "b"}),
        ("ml_02_vision_tasks_practice", {"whole_image": "a", "boxes": "b", "pixel_mask": "c"}),
        ("yolo_01_overview_practice", {"terms": "a", "train": "b", "predict": "a"}),
    ],
)
def test_foundation_quizzes_pass_without_python(tmp_path, task_id: str, answers: dict[str, str]) -> None:
    project = tmp_path / task_id
    project.mkdir()
    result = check_task(task_id, project, answers=answers)
    assert result["status"] == STATUS_OK
    assert result["ok"]


def test_quiz_requires_every_answer_and_reports_explanation(tmp_path) -> None:
    project = tmp_path / "quiz"
    project.mkdir()
    result = check_task("ml_02_vision_tasks_practice", project, answers={"boxes": "a"})
    assert result["status"] == STATUS_FAIL
    assert [item["question_id"] for item in result["diagnostics"]] == ["whole_image", "boxes", "pixel_mask"]
    assert "Детекция" in result["diagnostics"][1]["expected_text"]
    assert "рамку" in result["diagnostics"][1]["explanation"]


def test_unit_api_does_not_expose_quiz_key_and_hints_are_progressive(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    view = workspace.unit_view("ml_01_neural_networks", "operator")
    assert view["interaction"] == "quiz"
    assert "correct" not in str(view["quiz_questions"])
    assert "## Подсказки" not in view["markdown"]
    assert view["hints"] == []
    learner_lesson = (workspace.create_project("ml_01_neural_networks", "operator") / "lesson.md").read_text(encoding="utf-8")
    assert "## Подсказки" not in learner_lesson
    first = workspace.reveal_hint("ml_01_neural_networks", "operator")
    second = workspace.reveal_hint("ml_01_neural_networks", "operator")
    assert first["hints_revealed"] == 1
    assert second["hints_revealed"] == 2
    assert len(second["hints"]) == 2


def test_foundation_quiz_shows_and_checks_all_three_questions_at_once(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("ml_01_neural_networks", "operator")
    passed = workspace.run_check("ml_01_neural_networks_practice", track="operator",
                                 unit_id="ml_01_neural_networks",
                                 answers={"training": "a", "inference": "a", "confidence": "b"})
    assert passed["ok"]
    view = workspace.unit_view("ml_01_neural_networks", "operator")
    assert view["phase"] == "practice"
    assert view["task_id"] == "ml_01_neural_networks_practice"
    assert [question["id"] for question in view["quiz_questions"]] == ["training", "inference", "confidence"]
    assert view["mastered"]
