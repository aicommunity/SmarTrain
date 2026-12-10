from smartrain.core.training.course_reference_model import reference_model_path
from smartrain.services.learn.model_validation import verify


def test_packaged_checkpoint_loads_and_executes_in_independent_worker(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    context = {}
    ok, detail = verify("checkpoint", project, {"weights": str(reference_model_path())}, context)
    assert ok, detail
    evidence = context["independent_validations"][0]
    assert evidence["class_count"] == 2
    assert evidence["task"] == "detect"
    assert evidence["validator_version"] == 1
    assert not list(project.iterdir()), "worker evidence must remain outside learner inputs"
