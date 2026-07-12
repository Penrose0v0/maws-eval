"""Tests for maws_eval.metrics.rpe.

Two testing strategies, matching the module's two layers:
  - compute_rpe_from_correspondences: exact synthetic pixel
    correspondences (via geometry.projection), so expected reprojection
    error is known precisely (~0 for clean correspondences, elevated
    for deliberately noised ones).
  - compute_rpe_for_pair / compute_intra_agent_rpe /
    compute_inter_agent_rpe: a real ORB+BFMatcher pass over a
    synthetic textured (random-noise) image reused at every timestep
    with distinct camera poses. Reusing the same image content means
    ORB reliably self-matches its own keypoints at identical pixel
    positions (verified: ~1500 keypoints, all matched at distance 0),
    so with non-degenerate distinct poses the resulting 2-view
    triangulation is exact (~0 reprojection error) -- a real
    integration test, not just a "doesn't crash" smoke test.
"""

import numpy as np
import pytest

from maws_eval.geometry.camera import intrinsics_from_fov, intrinsics_to_matrix
from maws_eval.geometry.pairs import FramePair
from maws_eval.geometry.projection import build_projection_matrix, project_points
from maws_eval.metrics.rpe import (
    RpePairResult,
    aggregate_rpe_results,
    compute_inter_agent_rpe,
    compute_intra_agent_rpe,
    compute_rpe_for_pair,
    compute_rpe_from_correspondences,
)

_K = intrinsics_to_matrix(intrinsics_from_fov(fov_degrees=90.0, width=320, height=240))
_PAIR = FramePair(agent_a="A", timestep_a=0, agent_b="A", timestep_b=1, pair_type="intra")


def _pose(x_offset: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = [x_offset, 0.0, 0.0]
    return pose


def _synthetic_correspondences(num_points=50, seed=0):
    rng = np.random.RandomState(seed)
    points_world = np.column_stack(
        [rng.uniform(-2, 2, num_points), rng.uniform(-2, 2, num_points), rng.uniform(4, 10, num_points)]
    )
    pose_a, pose_b = _pose(0.0), _pose(1.0)
    P_a = build_projection_matrix(_K, pose_a)
    P_b = build_projection_matrix(_K, pose_b)
    points_a = project_points(P_a, points_world)
    points_b = project_points(P_b, points_world)
    return points_a, points_b, pose_a, pose_b


def test_compute_rpe_from_correspondences_valid_low_error():
    points_a, points_b, pose_a, pose_b = _synthetic_correspondences()

    result = compute_rpe_from_correspondences(points_a, points_b, (240, 320), (240, 320), _K, _K, pose_a, pose_b, _PAIR)

    assert result.valid is True
    assert result.num_matches == 50
    assert result.num_valid_matches == 50
    assert result.mean_rpe_px == pytest.approx(0.0, abs=1e-6)
    assert result.reason is None


def test_compute_rpe_from_correspondences_too_few_matches():
    points_a, points_b, pose_a, pose_b = _synthetic_correspondences(num_points=10)

    result = compute_rpe_from_correspondences(
        points_a, points_b, (240, 320), (240, 320), _K, _K, pose_a, pose_b, _PAIR, min_matches=30
    )

    assert result.valid is False
    assert result.reason == "too_few_matches"
    assert result.num_matches == 10


def test_compute_rpe_from_correspondences_too_few_valid_matches():
    points_a, points_b, pose_a, pose_b = _synthetic_correspondences()
    rng = np.random.RandomState(1)
    points_b_noisy = points_b + rng.uniform(-300, 300, size=points_b.shape)

    result = compute_rpe_from_correspondences(
        points_a, points_b_noisy, (240, 320), (240, 320), _K, _K, pose_a, pose_b, _PAIR
    )

    assert result.valid is False
    assert result.reason == "too_few_valid_matches"
    assert result.num_matches == 50
    assert result.num_valid_matches < 20


def test_aggregate_rpe_results_pools_valid_only():
    results = [
        RpePairResult("intra", "A", 0, "A", 1, valid=True, mean_rpe_px=1.0, median_rpe_px=1.0, num_matches=40, num_valid_matches=30),
        RpePairResult("intra", "A", 1, "A", 2, valid=True, mean_rpe_px=3.0, median_rpe_px=3.0, num_matches=40, num_valid_matches=20),
        RpePairResult("intra", "A", 2, "A", 3, valid=False, num_matches=40, num_valid_matches=5, reason="too_few_valid_matches"),
    ]

    agg = aggregate_rpe_results(results)

    assert agg.num_pairs == 3
    assert agg.num_valid_pairs == 2
    assert agg.valid_pair_ratio == pytest.approx(2 / 3)
    assert agg.mean_rpe_px == pytest.approx(2.0)
    assert agg.mean_num_valid_matches == pytest.approx(25.0)


def test_aggregate_rpe_results_all_invalid():
    results = [
        RpePairResult("intra", "A", 0, "A", 1, valid=False, num_matches=5, num_valid_matches=0, reason="too_few_matches"),
    ]

    agg = aggregate_rpe_results(results)

    assert agg.num_pairs == 1
    assert agg.num_valid_pairs == 0
    assert agg.valid_pair_ratio == 0.0
    assert np.isnan(agg.mean_rpe_px)


def _synthetic_frame(seed=42, size=(240, 320)):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, size=(size[0], size[1], 3), dtype=np.uint8)


def test_compute_rpe_for_pair_orb_pipeline_valid_low_error():
    frame = _synthetic_frame()
    pose_a, pose_b = _pose(0.0), _pose(1.0)

    result = compute_rpe_for_pair(frame, frame, _K, _K, pose_a, pose_b, _PAIR)

    assert result.valid is True
    assert result.num_matches >= 30
    assert result.mean_rpe_px < 1.0


def test_compute_intra_agent_rpe():
    frame = _synthetic_frame()
    frames = np.stack([frame] * 4)
    timesteps = [0, 1, 2, 3]
    poses = [_pose(float(i)) for i in timesteps]

    results, agg = compute_intra_agent_rpe("A", frames, timesteps, _K, poses, temporal_offsets=[1])

    assert len(results) == 3
    assert all(r.pair_type == "intra" for r in results)
    assert agg.num_pairs == 3
    assert agg.valid_pair_ratio == pytest.approx(1.0)
    assert agg.mean_rpe_px < 1.0


def test_compute_inter_agent_rpe_uses_timestep_intersection():
    frame = _synthetic_frame()
    frames_a = np.stack([frame] * 4)
    frames_b = np.stack([frame] * 3)
    timesteps_a = [0, 1, 2, 3]
    timesteps_b = [0, 1, 2]
    poses_a = [_pose(float(i)) for i in timesteps_a]
    poses_b = [_pose(float(i) + 0.5) for i in timesteps_b]

    results, agg = compute_inter_agent_rpe("A", frames_a, timesteps_a, _K, poses_a, "B", frames_b, timesteps_b, _K, poses_b)

    assert len(results) == 3  # intersection of timesteps, not len(frames_a)
    assert all(r.pair_type == "inter" for r in results)
    assert agg.valid_pair_ratio == pytest.approx(1.0)
