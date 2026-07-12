"""Tests for maws_eval.metrics.lpips_metric.

Skipped entirely if the optional `lpips` extra isn't installed, per
docs/CLAUDE.md ("Do not require LPIPS for basic CPU-only unit tests").
"""

import numpy as np
import pytest

pytest.importorskip("lpips")

from maws_eval.metrics.lpips_metric import compute_lpips  # noqa: E402

_RNG = np.random.RandomState(0)


def _random_video(num_frames=2, height=64, width=64, channels=3):
    return _RNG.randint(0, 256, size=(num_frames, height, width, channels), dtype=np.uint8)


def test_lpips_identity_case():
    video = _random_video()

    result = compute_lpips(video, video, device="cpu")

    assert result.num_frames == video.shape[0]
    assert len(result.per_frame) == video.shape[0]
    for v in result.per_frame:
        assert v == pytest.approx(0.0, abs=1e-4)


def test_lpips_differing_frames_higher():
    video = _random_video()
    noisy = np.clip(video.astype(int) + 60, 0, 255).astype(np.uint8)

    result = compute_lpips(video, noisy, device="cpu")

    assert all(v > 0.01 for v in result.per_frame)


def test_lpips_shape_mismatch_raises():
    video = _random_video()
    with pytest.raises(ValueError, match="does not match"):
        compute_lpips(video, video[:, :32, :, :], device="cpu")
