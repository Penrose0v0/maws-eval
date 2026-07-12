"""Tests for maws_eval.metrics.fvd.

Requires the optional `fvd` extra (torch) and a reachable/cached I3D
checkpoint (see metrics/fvd.py module docstring); skipped if either is
unavailable, per the same "don't require heavy/network deps for basic
tests" spirit as metrics/lpips_metric.py.
"""

import numpy as np
import pytest

pytest.importorskip("torch")

from maws_eval.metrics.fvd import (  # noqa: E402
    _default_weights_path,
    _ensure_i3d_weights,
    compute_fvd,
)

_RNG = np.random.RandomState(0)


@pytest.fixture(scope="module")
def i3d_weights_path():
    try:
        return _ensure_i3d_weights(_default_weights_path())
    except Exception as e:
        pytest.skip(f"I3D checkpoint unavailable: {e}")


def _random_videos(num_videos, num_frames=16, height=64, width=64):
    return [
        _RNG.randint(0, 256, size=(num_frames, height, width, 3), dtype=np.uint8)
        for _ in range(num_videos)
    ]


def test_fvd_identical_sets_near_zero(i3d_weights_path):
    videos = _random_videos(4)

    result = compute_fvd(videos, videos, device="cpu", weights_path=i3d_weights_path)

    assert result.num_gt_clips == 4
    assert result.num_gen_clips == 4
    assert result.fvd == pytest.approx(0.0, abs=1.0)


def test_fvd_differing_sets_higher(i3d_weights_path):
    gt_videos = _random_videos(4)
    gen_videos = [np.clip(v.astype(int) + 80, 0, 255).astype(np.uint8) for v in gt_videos]

    result = compute_fvd(gt_videos, gen_videos, device="cpu", weights_path=i3d_weights_path)

    assert result.fvd > 1.0


def test_fvd_not_enough_frames_raises(i3d_weights_path):
    short_videos = _random_videos(2, num_frames=8)  # shorter than clip_len=16

    with pytest.raises(ValueError, match="not enough frames"):
        compute_fvd(
            short_videos, short_videos, clip_len=16, device="cpu", weights_path=i3d_weights_path
        )


def test_fvd_splits_multiple_clips_per_video(i3d_weights_path):
    videos = _random_videos(2, num_frames=33)  # 2 clips of 16 each, 1 frame dropped

    result = compute_fvd(videos, videos, clip_len=16, device="cpu", weights_path=i3d_weights_path)

    assert result.num_gt_clips == 4
    assert result.num_gen_clips == 4
