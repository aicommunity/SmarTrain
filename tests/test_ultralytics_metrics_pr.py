from __future__ import annotations

import numpy as np

from smartrain.core.inference.ultralytics_metrics_pr import integrate_pr_curve


def test_integrate_pr_curve_uses_numpy_two_api() -> None:
    assert integrate_pr_curve(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.5


def test_integrate_pr_curve_falls_back_to_numpy_one_api(monkeypatch) -> None:
    monkeypatch.setattr(np, "trapezoid", None, raising=False)
    monkeypatch.setattr(np, "trapz", lambda _precision, _recall: 0.25, raising=False)

    assert integrate_pr_curve(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.25
