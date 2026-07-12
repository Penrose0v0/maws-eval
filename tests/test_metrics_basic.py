"""Tests for maws_eval.metrics.psnr / ssim."""

import numpy as np
import pytest

from maws_eval.metrics.psnr import compute_psnr
from maws_eval.metrics.ssim import compute_ssim

_RNG = np.random.RandomState(0)


def _random_video(num_frames=4, height=32, width=32, channels=3):
    return _RNG.randint(0, 256, size=(num_frames, height, width, channels), dtype=np.uint8)


def test_psnr_identity_case():
    video = _random_video()

    result = compute_psnr(video, video)

    assert result.num_frames == video.shape[0]
    assert len(result.per_frame) == video.shape[0]
    assert all(v == float("inf") for v in result.per_frame)
    assert result.mean == float("inf")


def test_psnr_differing_frames_is_finite_and_lower():
    video = _random_video()
    noisy = np.clip(video.astype(int) + 40, 0, 255).astype(np.uint8)

    result = compute_psnr(video, noisy)

    assert all(np.isfinite(v) for v in result.per_frame)
    assert result.mean < 30  # a uniform +40 shift is a large, low-PSNR distortion


def test_psnr_shape_mismatch_raises():
    video = _random_video()
    with pytest.raises(ValueError, match="does not match"):
        compute_psnr(video, video[:, :16, :, :])


def test_ssim_identity_case():
    video = _random_video()

    result = compute_ssim(video, video)

    assert result.num_frames == video.shape[0]
    assert len(result.per_frame) == video.shape[0]
    for v in result.per_frame:
        assert v == pytest.approx(1.0, abs=1e-6)
    assert result.mean == pytest.approx(1.0, abs=1e-6)
    assert result.std == pytest.approx(0.0, abs=1e-6)


def test_ssim_differing_frames_is_lower():
    video = _random_video()
    noisy = np.clip(video.astype(int) + 40, 0, 255).astype(np.uint8)

    result = compute_ssim(video, noisy)

    assert all(v < 1.0 for v in result.per_frame)


def test_ssim_shape_mismatch_raises():
    video = _random_video()
    with pytest.raises(ValueError, match="does not match"):
        compute_ssim(video, video[:, :16, :, :])
