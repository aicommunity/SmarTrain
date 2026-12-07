import pytest

from smartrain.workflows.learn import learn_cli

pytestmark = [pytest.mark.learn, pytest.mark.learn_slow]


def test_ult_02_train_cpu(tmp_path) -> None:
    root = tmp_path / "learn"
    learn_cli.main(["start", "ult_02_train", "--root", str(root)])
    with pytest.raises(SystemExit) as exc:
        learn_cli.main(["check", "--device", "cpu", "--root", str(root)])
    assert exc.value.code in (0, None)
