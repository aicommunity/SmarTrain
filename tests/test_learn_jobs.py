from __future__ import annotations

import pytest

from smartrain.services.learn.jobs import WorkspaceJobLease
from smartrain.services.learn.workspace import LearningError, LearningWorkspace

pytestmark = pytest.mark.learn


def test_workspace_execution_lease_is_exclusive_and_released(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    first = WorkspaceJobLease(workspace, "first")
    second = WorkspaceJobLease(workspace, "second")
    first.acquire()
    try:
        with pytest.raises(LearningError, match="уже выполняется"):
            second.acquire()
    finally:
        first.release()
    second.acquire()
    second.release()
