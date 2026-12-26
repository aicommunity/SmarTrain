"""Backward-compatible re-export; implementation in services.testing."""

from smartrain.services.testing import unified_metrics_adapter as _impl

UnifiedGtRow = _impl.UnifiedGtRow
collect_ultralytics_style_gt = _impl.collect_ultralytics_style_gt
