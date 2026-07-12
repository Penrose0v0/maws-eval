"""Tests for maws_eval.metrics.aggregate.aggregate_frame_metric_results."""

import pytest

from maws_eval.metrics.aggregate import FrameMetricResult, aggregate_frame_metric_results


def test_aggregate_pools_all_per_frame_values():
    a = FrameMetricResult(mean=10.0, std=0.0, per_frame=[10.0, 10.0], num_frames=2)
    b = FrameMetricResult(mean=20.0, std=0.0, per_frame=[20.0], num_frames=1)

    combined = aggregate_frame_metric_results([a, b])

    assert combined.num_frames == 3
    assert combined.per_frame == [10.0, 10.0, 20.0]
    # Pooled mean weights each frame equally, not each input result equally:
    # (10 + 10 + 20) / 3, not (10 + 20) / 2.
    assert combined.mean == pytest.approx(40.0 / 3)


def test_aggregate_empty_list():
    combined = aggregate_frame_metric_results([])

    assert combined.num_frames == 0
    assert combined.per_frame == []
