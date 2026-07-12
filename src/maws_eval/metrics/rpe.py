"""Intra-agent and inter-agent RPE (reprojection error).

Feature-based estimated reprojection error using generated RGB frames,
known camera intrinsics, and known camera poses (no depth). See
docs/RPE_SPEC.md for the full algorithm spec.

This is split into two layers:
  - `compute_rpe_from_correspondences`: the pure geometry (triangulate,
    reproject, filter) given already-matched pixel correspondences.
    Precisely testable with synthetic points (see test_projection.py-
    style setups), independent of feature detection.
  - `compute_rpe_for_pair`: the full pipeline, adding ORB detection +
    BFMatcher matching on real frames (docs/RPE_SPEC.md's "Feature
    Matching" section) on top of the pure geometry above.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from maws_eval.geometry.pairs import FramePair, sample_inter_agent_pairs, sample_intra_agent_pairs
from maws_eval.geometry.projection import (
    build_projection_matrix,
    camera_space_depth,
    project_points,
    triangulate_points,
)


@dataclass
class RpePairResult:
    """Result for one frame pair, per docs/RPE_SPEC.md's "Output Per Pair"."""

    pair_type: str
    agent_a: str
    timestep_a: int
    agent_b: str
    timestep_b: int
    valid: bool
    mean_rpe_px: Optional[float] = None
    median_rpe_px: Optional[float] = None
    num_matches: int = 0
    num_valid_matches: int = 0
    valid_ratio: Optional[float] = None
    reason: Optional[str] = None


@dataclass
class RpeAggregateResult:
    """Aggregate over many RpePairResults, per docs/RPE_SPEC.md's "Aggregation"."""

    mean_rpe_px: float
    median_rpe_px: float
    std_rpe_px: float
    num_pairs: int
    num_valid_pairs: int
    valid_pair_ratio: float
    mean_num_valid_matches: float


def _detect_and_match_features(frame_a: np.ndarray, frame_b: np.ndarray, max_features: int, max_matches: int):
    """ORB detect + BFMatcher(Hamming, crossCheck) + keep best max_matches.

    Returns (points_a, points_b), each [N, 2] pixel coordinates, N <= max_matches.
    """
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(gray_b, None)

    if descriptors_a is None or descriptors_b is None:
        return np.empty((0, 2)), np.empty((0, 2))

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(descriptors_a, descriptors_b), key=lambda m: m.distance)[:max_matches]

    points_a = np.array([keypoints_a[m.queryIdx].pt for m in matches], dtype=np.float64)
    points_b = np.array([keypoints_b[m.trainIdx].pt for m in matches], dtype=np.float64)
    return points_a, points_b


def compute_rpe_from_correspondences(
    points_a: np.ndarray,
    points_b: np.ndarray,
    image_shape_a,
    image_shape_b,
    K_a: np.ndarray,
    K_b: np.ndarray,
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    pair: FramePair,
    min_matches: int = 30,
    min_valid_matches: int = 20,
    max_reprojection_error_px: float = 50.0,
) -> RpePairResult:
    """RPE for one pair, given already-matched pixel correspondences.

    `image_shape_a`/`image_shape_b` are (height, width) tuples, used to
    discard reprojections that land outside the image bounds.
    """
    num_matches = len(points_a)

    def invalid(reason: str, num_valid_matches: int = 0) -> RpePairResult:
        return RpePairResult(
            pair_type=pair.pair_type,
            agent_a=pair.agent_a,
            timestep_a=pair.timestep_a,
            agent_b=pair.agent_b,
            timestep_b=pair.timestep_b,
            valid=False,
            num_matches=num_matches,
            num_valid_matches=num_valid_matches,
            reason=reason,
        )

    if num_matches < min_matches:
        return invalid("too_few_matches")

    P_a = build_projection_matrix(K_a, pose_a)
    P_b = build_projection_matrix(K_b, pose_b)

    # Some ORB matches (e.g. near-degenerate epipolar geometry) triangulate
    # to points at infinity or produce non-finite reprojections; that's an
    # expected outcome here, filtered out below via the isfinite checks.
    with np.errstate(invalid="ignore", divide="ignore"):
        points_3d = triangulate_points(P_a, P_b, points_a, points_b)

        proj_a = project_points(P_a, points_3d)
        proj_b = project_points(P_b, points_3d)
        err = 0.5 * (np.linalg.norm(proj_a - points_a, axis=1) + np.linalg.norm(proj_b - points_b, axis=1))

        depth_a = camera_space_depth(pose_a, points_3d)
        depth_b = camera_space_depth(pose_b, points_3d)

    height_a, width_a = image_shape_a
    height_b, width_b = image_shape_b

    valid_mask = (
        np.isfinite(err)
        & np.isfinite(proj_a).all(axis=1)
        & np.isfinite(proj_b).all(axis=1)
        & (depth_a > 0)
        & (depth_b > 0)
        & (proj_a[:, 0] >= 0) & (proj_a[:, 0] < width_a) & (proj_a[:, 1] >= 0) & (proj_a[:, 1] < height_a)
        & (proj_b[:, 0] >= 0) & (proj_b[:, 0] < width_b) & (proj_b[:, 1] >= 0) & (proj_b[:, 1] < height_b)
        & (err < max_reprojection_error_px)
    )
    num_valid_matches = int(valid_mask.sum())

    if num_valid_matches < min_valid_matches:
        return invalid("too_few_valid_matches", num_valid_matches=num_valid_matches)

    valid_err = err[valid_mask]
    return RpePairResult(
        pair_type=pair.pair_type,
        agent_a=pair.agent_a,
        timestep_a=pair.timestep_a,
        agent_b=pair.agent_b,
        timestep_b=pair.timestep_b,
        valid=True,
        mean_rpe_px=float(np.mean(valid_err)),
        median_rpe_px=float(np.median(valid_err)),
        num_matches=num_matches,
        num_valid_matches=num_valid_matches,
        valid_ratio=num_valid_matches / num_matches,
    )


def compute_rpe_for_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    K_a: np.ndarray,
    K_b: np.ndarray,
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    pair: FramePair,
    max_features: int = 2000,
    max_matches: int = 500,
    min_matches: int = 30,
    min_valid_matches: int = 20,
    max_reprojection_error_px: float = 50.0,
) -> RpePairResult:
    """Full per-pair RPE: ORB feature matching, then geometric RPE."""
    points_a, points_b = _detect_and_match_features(frame_a, frame_b, max_features, max_matches)
    return compute_rpe_from_correspondences(
        points_a,
        points_b,
        frame_a.shape[:2],
        frame_b.shape[:2],
        K_a,
        K_b,
        pose_a,
        pose_b,
        pair,
        min_matches=min_matches,
        min_valid_matches=min_valid_matches,
        max_reprojection_error_px=max_reprojection_error_px,
    )


def aggregate_rpe_results(results: List[RpePairResult]) -> RpeAggregateResult:
    """Aggregate over valid pairs only. Does not hide invalid pairs — they
    are reflected in num_pairs/num_valid_pairs/valid_pair_ratio."""
    num_pairs = len(results)
    valid_results = [r for r in results if r.valid]
    num_valid_pairs = len(valid_results)

    if not valid_results:
        return RpeAggregateResult(
            mean_rpe_px=float("nan"),
            median_rpe_px=float("nan"),
            std_rpe_px=float("nan"),
            num_pairs=num_pairs,
            num_valid_pairs=0,
            valid_pair_ratio=(num_valid_pairs / num_pairs) if num_pairs else float("nan"),
            mean_num_valid_matches=float("nan"),
        )

    means = np.array([r.mean_rpe_px for r in valid_results])
    return RpeAggregateResult(
        mean_rpe_px=float(np.mean(means)),
        median_rpe_px=float(np.median([r.median_rpe_px for r in valid_results])),
        std_rpe_px=float(np.std(means)),
        num_pairs=num_pairs,
        num_valid_pairs=num_valid_pairs,
        valid_pair_ratio=num_valid_pairs / num_pairs,
        mean_num_valid_matches=float(np.mean([r.num_valid_matches for r in valid_results])),
    )


def compute_intra_agent_rpe(
    agent: str,
    frames: np.ndarray,
    timesteps: Sequence[int],
    K: np.ndarray,
    poses: Sequence[np.ndarray],
    temporal_offsets: Sequence[int] = (1, 2, 4, 8),
    **rpe_kwargs,
):
    """Intra-agent RPE over one agent's full frame sequence.

    `poses[i]`/`frames[i]` must correspond to `timesteps[i]`.
    Returns (per_pair_results, aggregate_result).
    """
    pairs = sample_intra_agent_pairs(agent, timesteps, temporal_offsets)
    index_by_timestep = {t: i for i, t in enumerate(timesteps)}

    results = [
        compute_rpe_for_pair(
            frames[index_by_timestep[pair.timestep_a]],
            frames[index_by_timestep[pair.timestep_b]],
            K,
            K,
            poses[index_by_timestep[pair.timestep_a]],
            poses[index_by_timestep[pair.timestep_b]],
            pair,
            **rpe_kwargs,
        )
        for pair in pairs
    ]
    return results, aggregate_rpe_results(results)


def compute_inter_agent_rpe(
    agent_a: str,
    frames_a: np.ndarray,
    timesteps_a: Sequence[int],
    K_a: np.ndarray,
    poses_a: Sequence[np.ndarray],
    agent_b: str,
    frames_b: np.ndarray,
    timesteps_b: Sequence[int],
    K_b: np.ndarray,
    poses_b: Sequence[np.ndarray],
    **rpe_kwargs,
):
    """Inter-agent RPE (same-timestep pairs) between two agents.

    Returns (per_pair_results, aggregate_result).
    """
    pairs = sample_inter_agent_pairs(agent_a, timesteps_a, agent_b, timesteps_b)
    index_by_timestep_a = {t: i for i, t in enumerate(timesteps_a)}
    index_by_timestep_b = {t: i for i, t in enumerate(timesteps_b)}

    results = [
        compute_rpe_for_pair(
            frames_a[index_by_timestep_a[pair.timestep_a]],
            frames_b[index_by_timestep_b[pair.timestep_b]],
            K_a,
            K_b,
            poses_a[index_by_timestep_a[pair.timestep_a]],
            poses_b[index_by_timestep_b[pair.timestep_b]],
            pair,
            **rpe_kwargs,
        )
        for pair in pairs
    ]
    return results, aggregate_rpe_results(results)
