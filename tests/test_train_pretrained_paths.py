from pathlib import Path
from unittest.mock import Mock

import pytest

from smartrain.core.runtime.run_artifacts import preferred_run_model_path
from smartrain.core.runtime.workspace_paths import WORKSPACE_ENV_VAR
from smartrain.services.training.train_cli_main import main


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--pretrained-weights", "parts.pt"),
        ("--pretrained-run", "parts"),
        ("--pretrained-model", "parts"),
    ],
)
def test_pretrained_source_without_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    option: str, value: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(WORKSPACE_ENV_VAR, raising=False)
    train = Mock(return_value=0)
    weights = tmp_path / "parts.pt"
    if option == "--pretrained-run":
        weights = Path(preferred_run_model_path(str(tmp_path / value)))
        weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    status = main(
        ["--data", "data", "--target-path", "runs", "--device", "cpu", option, value],
        run_resume_command_cb=Mock(),
        run_calc_confidence_command_cb=Mock(),
        run_train_after_setup_cb=train,
    )
    if option == "--pretrained-model":
        assert status == 2
        assert "--pretrained-model requires --workspace" in capsys.readouterr().out
        train.assert_not_called()
    else:
        assert status == 0
        train.assert_called_once()
        assert train.call_args.kwargs["workspace_root"] is None
        assert train.call_args.kwargs["model_version"] == str(weights)
