from pathlib import Path

import pytest

from smartrain.services.learn.practice import FUNCTIONS, matches, probe

pytestmark = pytest.mark.learn


def test_frames(tmp_path: Path):
    script = tmp_path / "solution.py"
    head = "def predict_frames(model,sources,config): return model.predict(source=sources,**config)\n"
    for expr in ("2", "sum(len(x) for x in frames.values())", "sum(not x for x in frames.values())",
                 "len([x for x in frames.values() if not x])"):
        script.write_text(head + """
def summarize(frames):
    counts = {}
    for ids in frames.values():
        for i in ids:
            counts[str(i)] = counts.get(str(i), 0) + 1
    return dict(classes=counts,total=sum(counts.values()),empty=""" + expr + ")", encoding="utf-8")
        ok, detail = probe("ult_04_predict", tmp_path)
        assert ok == ("not x" in expr), detail
    assert not matches(True, 1)
    assert not matches(float("nan"), 0.0)


@pytest.mark.parametrize("unit", list(FUNCTIONS))
def test_example_and_starter(unit, tmp_path):
    import runpy
    import shutil
    solutions = runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"]
    source = Path(__file__).resolve().parents[1] / "smartrain/courses/starters" / unit / "solution.py"
    shutil.copyfile(source, tmp_path / "solution.py")
    assert not probe(unit, tmp_path)[0]
    (tmp_path / "solution.py").write_text(solutions[unit], encoding="utf-8")
    ok, detail = probe(unit, tmp_path)
    assert ok, detail


def test_direct_training_bypasses_cache(tmp_path):
    (tmp_path / "solution.py").write_text(
        "def train_model(config, model_factory, train_or_reuse):\n"
        "    return model_factory(config['weights']).train(**config['options'])\n",
        encoding="utf-8")
    assert not probe("ult_02_train", tmp_path)[0]
