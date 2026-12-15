from __future__ import annotations

import pytest

from smartrain.services.learn.checking import STATUS_FAIL, STATUS_OK, check_task
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn


@pytest.mark.parametrize(
    ("task_id", "answers"),
    [
        ("ml_01_neural_networks_practice", {"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                                             "small_detail": "a", "inference": "a", "confidence": "b"}),
        ("ml_01b_training_practice", {"epoch": "b", "gradient_step": "b", "val_role": "a", "overfit": "c",
                                       "best_checkpoint": "b", "test_leakage": "a"}),
        ("ml_02_vision_tasks_practice", {"whole_image": "a", "boxes": "b", "pixel_mask": "c",
                                         "instance_seg": "d", "contours": "c", "association": "c"}),
        ("yolo_01_overview_practice", {"terms": "a", "model_classes": "b", "train": "b", "predict": "a",
                                       "nms": "b", "cpu_baseline": "b"}),
    ],
)
def test_foundation_quizzes_pass_without_python(tmp_path, task_id: str, answers: dict[str, str]) -> None:
    project = tmp_path / task_id
    project.mkdir()
    result = check_task(task_id, project, answers=answers)
    assert result["status"] == STATUS_OK
    assert result["ok"]


def test_quiz_incomplete_answer_stays_ungraded_and_wrong_answer_has_explanation(tmp_path) -> None:
    project = tmp_path / "quiz"
    project.mkdir()
    result = check_task("ml_02_vision_tasks_practice", project, answers={"boxes": "a"})
    assert result["status"] == STATUS_FAIL
    assert len(result["diagnostics"]) == 6
    assert result["diagnostics"][0]["correct"] is None
    assert "expected_text" not in result["diagnostics"][0]
    wrong = result["diagnostics"][1]
    assert wrong["hint"] and not {"expected_text", "explanation", "selected_why"} & wrong.keys()


def test_unit_api_does_not_expose_quiz_key_and_hints_are_progressive(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    view = workspace.unit_view("ml_01_neural_networks", "operator")
    assert view["interaction"] == "quiz"
    public = str(view["quiz_questions"]) + str(view["quiz_stimuli"])
    assert "correct" not in public and "why" not in public and "explanation" not in public
    assert len(view["quiz_questions"]) == 6
    assert {item["id"] for item in view["quiz_stimuli"]} == {"tensor_shapes", "edge_filter", "small_object"}
    assert all(item["table"]["columns"] and item["table"]["rows"] for item in view["quiz_stimuli"])
    assert "## Подсказки" not in view["markdown"]
    assert view["hints"] == []
    learner_lesson = (workspace.create_project("ml_01_neural_networks", "operator") / "lesson.md").read_text(encoding="utf-8")
    assert "## Подсказки" not in learner_lesson
    first = workspace.reveal_hint("ml_01_neural_networks", "operator")
    second = workspace.reveal_hint("ml_01_neural_networks", "operator")
    assert first["hints_revealed"] == 1
    assert second["hints_revealed"] == 2
    assert len(second["hints"]) == 2


def test_foundation_quiz_shows_and_checks_all_six_questions_at_once(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.create_project("ml_01_neural_networks", "operator")
    passed = workspace.run_check("ml_01_neural_networks_practice", track="operator",
                                 unit_id="ml_01_neural_networks",
                                 answers={"tensor_batch": "a", "normalization": "a", "conv_edge": "a",
                                          "small_detail": "a", "inference": "a", "confidence": "b"})
    assert passed["ok"]
    view = workspace.unit_view("ml_01_neural_networks", "operator")
    assert view["phase"] == "practice"
    assert view["task_id"] == "ml_01_neural_networks_practice"
    assert [question["id"] for question in view["quiz_questions"]] == [
        "tensor_batch", "normalization", "conv_edge", "small_detail", "inference", "confidence"
    ]
    assert view["mastered"]
