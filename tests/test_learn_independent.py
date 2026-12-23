from pathlib import Path

import pytest

from smartrain.services.learn.practice import matches, probe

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
