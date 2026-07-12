"""Tests for maws_eval.geometry.projection."""

import numpy as np

from maws_eval.geometry.camera import intrinsics_from_fov, intrinsics_to_matrix
from maws_eval.geometry.projection import (
    build_projection_matrix,
    camera_space_depth,
    project_points,
    triangulate_points,
)

# Camera A at the world origin, camera B translated 1 unit along +X, both
# with identity rotation (looking down +Z in this synthetic setup).
_POSE_A = np.eye(4)
_POSE_B = np.eye(4)
_POSE_B[:3, 3] = [1.0, 0.0, 0.0]

_K = intrinsics_to_matrix(intrinsics_from_fov(fov_degrees=90.0, width=100, height=100))

_POINTS_WORLD = np.array(
    [
        [0.0, 0.0, 5.0],
        [1.0, 0.0, 5.0],
        [-1.0, 0.0, 6.0],
        [0.0, 1.0, 5.0],
        [0.0, -1.0, 7.0],
    ]
)


def test_build_projection_matrix_shape():
    P = build_projection_matrix(_K, _POSE_A)
    assert P.shape == (3, 4)


def test_triangulate_recovers_known_points():
    P_a = build_projection_matrix(_K, _POSE_A)
    P_b = build_projection_matrix(_K, _POSE_B)

    points_a_2d = project_points(P_a, _POINTS_WORLD)
    points_b_2d = project_points(P_b, _POINTS_WORLD)

    triangulated = triangulate_points(P_a, P_b, points_a_2d, points_b_2d)

    assert np.allclose(triangulated, _POINTS_WORLD, atol=1e-3)


def test_reprojection_matches_original_pixels():
    P_a = build_projection_matrix(_K, _POSE_A)
    P_b = build_projection_matrix(_K, _POSE_B)

    points_a_2d = project_points(P_a, _POINTS_WORLD)
    points_b_2d = project_points(P_b, _POINTS_WORLD)

    triangulated = triangulate_points(P_a, P_b, points_a_2d, points_b_2d)

    reproj_a = project_points(P_a, triangulated)
    reproj_b = project_points(P_b, triangulated)

    assert np.allclose(reproj_a, points_a_2d, atol=1e-3)
    assert np.allclose(reproj_b, points_b_2d, atol=1e-3)


def test_camera_space_depth_matches_world_z_for_identity_rotation():
    depth_a = camera_space_depth(_POSE_A, _POINTS_WORLD)
    assert np.allclose(depth_a, _POINTS_WORLD[:, 2])

    # Camera B is only translated along X, so depth (Z) is unaffected.
    depth_b = camera_space_depth(_POSE_B, _POINTS_WORLD)
    assert np.allclose(depth_b, _POINTS_WORLD[:, 2])


def test_camera_space_depth_negative_behind_camera():
    behind = np.array([[0.0, 0.0, -3.0]])
    depth = camera_space_depth(_POSE_A, behind)
    assert depth[0] < 0
