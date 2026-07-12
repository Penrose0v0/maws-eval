"""Tests for maws_eval.geometry.camera."""

import numpy as np
import pytest

from maws_eval.data.schema import ParsedTrajectory, RawAction, RawPose, RawTrajectoryFrame
from maws_eval.geometry.camera import (
    intrinsics_from_fov,
    intrinsics_to_matrix,
    is_valid_pose_matrix,
    raw_pose_to_camera_pose,
    trajectory_to_camera_poses,
    yaw_pitch_to_rotation_matrix,
)


def test_intrinsics_from_fov_horizontal():
    intrinsics = intrinsics_from_fov(fov_degrees=90.0, width=100, height=50, fov_axis="horizontal")

    # fov=90deg -> tan(45deg) == 1, so fx == width / 2.
    assert intrinsics.fx == pytest.approx(50.0)
    assert intrinsics.fy == pytest.approx(50.0)
    assert intrinsics.cx == pytest.approx(50.0)
    assert intrinsics.cy == pytest.approx(25.0)
    assert intrinsics.width == 100
    assert intrinsics.height == 50


def test_intrinsics_from_fov_vertical():
    intrinsics = intrinsics_from_fov(fov_degrees=90.0, width=100, height=50, fov_axis="vertical")

    assert intrinsics.fy == pytest.approx(25.0)
    assert intrinsics.fx == pytest.approx(25.0)


def test_intrinsics_from_fov_invalid_axis_raises():
    with pytest.raises(ValueError, match="fov_axis"):
        intrinsics_from_fov(fov_degrees=90.0, width=100, height=50, fov_axis="diagonal")


def test_intrinsics_to_matrix():
    intrinsics = intrinsics_from_fov(fov_degrees=90.0, width=100, height=50)

    K = intrinsics_to_matrix(intrinsics)

    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(intrinsics.fx)
    assert K[1, 1] == pytest.approx(intrinsics.fy)
    assert K[0, 2] == pytest.approx(intrinsics.cx)
    assert K[1, 2] == pytest.approx(intrinsics.cy)
    assert K[2] == pytest.approx([0.0, 0.0, 1.0])


def test_is_valid_pose_matrix_identity_is_valid():
    assert is_valid_pose_matrix(np.eye(4)) is True


def test_is_valid_pose_matrix_rejects_wrong_shape():
    assert is_valid_pose_matrix(np.eye(3)) is False


def test_is_valid_pose_matrix_rejects_bad_bottom_row():
    matrix = np.eye(4)
    matrix[3, 3] = 2.0
    assert is_valid_pose_matrix(matrix) is False


def test_is_valid_pose_matrix_rejects_non_orthonormal_rotation():
    matrix = np.eye(4)
    matrix[:3, :3] *= 2.0  # scaling, not a rotation
    assert is_valid_pose_matrix(matrix) is False


def test_is_valid_pose_matrix_rejects_reflection():
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag([1.0, 1.0, -1.0])  # orthonormal but det == -1
    assert is_valid_pose_matrix(matrix) is False


def test_is_valid_pose_matrix_accepts_valid_rotation_and_translation():
    rotation = yaw_pitch_to_rotation_matrix(yaw=0.7, pitch=-0.3)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [1.0, 2.0, 3.0]
    assert is_valid_pose_matrix(matrix) is True


def test_yaw_pitch_to_rotation_matrix_zero_is_identity():
    rotation = yaw_pitch_to_rotation_matrix(yaw=0.0, pitch=0.0)
    assert np.allclose(rotation, np.eye(3))


def test_yaw_pitch_to_rotation_matrix_is_orthonormal():
    rotation = yaw_pitch_to_rotation_matrix(yaw=1.234, pitch=-0.567)
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(rotation), 1.0)


def test_raw_pose_to_camera_pose():
    raw_pose = RawPose(position=(1.0, 2.0, 3.0), yaw=0.5, pitch=-0.2, angle_unit="radian")

    camera_pose = raw_pose_to_camera_pose(raw_pose)

    assert is_valid_pose_matrix(camera_pose.matrix) is True
    assert np.allclose(camera_pose.matrix[:3, 3], [1.0, 2.0, 3.0])


def test_raw_pose_to_camera_pose_rejects_non_radian_angle_unit():
    raw_pose = RawPose(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, angle_unit="degree")

    with pytest.raises(NotImplementedError, match="radian"):
        raw_pose_to_camera_pose(raw_pose)


def test_trajectory_to_camera_poses():
    frames = [
        RawTrajectoryFrame(
            timestep=i,
            pose=RawPose(position=(float(i), 0.0, 0.0), yaw=0.0, pitch=0.0),
            action=RawAction(raw={}),
            relative_time_ms=i * 50.0,
            episode_id=0,
        )
        for i in range(3)
    ]
    trajectory = ParsedTrajectory(episode_id=0, frames=frames)

    poses, timesteps = trajectory_to_camera_poses(trajectory)

    assert timesteps == [0, 1, 2]
    assert poses.shape == (3, 4, 4)
    for i in range(3):
        assert is_valid_pose_matrix(poses[i]) is True
        assert np.allclose(poses[i, :3, 3], [float(i), 0.0, 0.0])
