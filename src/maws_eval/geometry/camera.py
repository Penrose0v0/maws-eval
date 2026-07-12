"""Camera intrinsics and pose utilities.

Conversions such as FOV -> camera matrix, and pose matrix validation,
operating on CameraIntrinsics / CameraPose from maws_eval.data.schema.

Also bridges the SolarisEngine raw trajectory adapter (data/loader.py's
RawPose: position + yaw/pitch) to the CameraPose (4x4 T_c2w matrix)
convention used by docs/RPE_SPEC.md, via `raw_pose_to_camera_pose`/
`trajectory_to_camera_poses`.
"""

from typing import List, Tuple

import numpy as np

from maws_eval.data.schema import CameraIntrinsics, CameraPose, ParsedTrajectory, RawPose


def intrinsics_from_fov(fov_degrees: float, width: int, height: int, fov_axis: str = "horizontal") -> CameraIntrinsics:
    """Build CameraIntrinsics from a field of view, in degrees.

    Assumes a centered principal point (cx=width/2, cy=height/2) and
    square pixels (fx == fy in world units; they differ numerically
    only because width != height).
    """
    if fov_axis not in ("horizontal", "vertical"):
        raise ValueError(f"fov_axis must be 'horizontal' or 'vertical', got {fov_axis!r}")

    fov_rad = np.deg2rad(fov_degrees)
    if fov_axis == "horizontal":
        fx = width / (2 * np.tan(fov_rad / 2))
        fy = fx
    else:
        fy = height / (2 * np.tan(fov_rad / 2))
        fx = fy

    return CameraIntrinsics(fx=fx, fy=fy, cx=width / 2, cy=height / 2, width=width, height=height)


def intrinsics_to_matrix(intrinsics: CameraIntrinsics) -> np.ndarray:
    """Build the 3x3 camera matrix K from CameraIntrinsics."""
    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ]
    )


def is_valid_pose_matrix(matrix: np.ndarray, atol: float = 1e-4) -> bool:
    """Check that `matrix` is a valid 4x4 rigid-body transform.

    Requires: shape (4,4); bottom row [0,0,0,1]; top-left 3x3 rotation
    block orthonormal (R^T @ R == I) with determinant +1 (a proper
    rotation, not a reflection).
    """
    matrix = np.asarray(matrix)
    if matrix.shape != (4, 4):
        return False
    if not np.allclose(matrix[3, :], [0.0, 0.0, 0.0, 1.0], atol=atol):
        return False

    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=atol):
        return False
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=atol):
        return False
    return True


def yaw_pitch_to_rotation_matrix(yaw: float, pitch: float) -> np.ndarray:
    """Build a camera-to-world rotation matrix from yaw/pitch (radians).

    Convention (right-handed, Y-up world axes): yaw rotates about the
    world +Y axis, pitch rotates about the resulting local +X axis,
    applied as R = R_y(yaw) @ R_x(pitch). This is a standard FPS-camera
    Euler convention -- it is NOT yet verified against SolarisEngine/
    Minecraft's exact axis and sign convention. Treat the absolute
    rotation direction as provisional until calibrated against known
    camera motion in the dataset (see docs/CLAUDE.md, "Raw SolarisEngine
    Trajectory Adapter").
    """
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)

    r_yaw = np.array(
        [
            [cos_yaw, 0.0, sin_yaw],
            [0.0, 1.0, 0.0],
            [-sin_yaw, 0.0, cos_yaw],
        ]
    )
    r_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_pitch, -sin_pitch],
            [0.0, sin_pitch, cos_pitch],
        ]
    )
    return r_yaw @ r_pitch


def raw_pose_to_camera_pose(raw_pose: RawPose) -> CameraPose:
    """Build a CameraPose (4x4 T_c2w) from a RawPose (position + yaw/pitch).

    TODO: `raw_pose.position_type` is not applied here -- `position` is
    used directly as the camera center, even though RawPose's own
    docstring caveat says it may not be an exact camera-center
    coordinate. Revisit once SolarisEngine's exact convention (camera
    offset from the given position, if any) is confirmed.
    """
    if raw_pose.angle_unit != "radian":
        raise NotImplementedError(
            f"raw_pose_to_camera_pose only supports angle_unit='radian' so far, got {raw_pose.angle_unit!r}"
        )

    matrix = np.eye(4)
    matrix[:3, :3] = yaw_pitch_to_rotation_matrix(raw_pose.yaw, raw_pose.pitch)
    matrix[:3, 3] = raw_pose.position
    return CameraPose(matrix=matrix)


def trajectory_to_camera_poses(trajectory: ParsedTrajectory) -> Tuple[np.ndarray, List[int]]:
    """Convert a ParsedTrajectory into (poses, timesteps) for RPE.

    `poses` is a [T, 4, 4] array (one T_c2w matrix per trajectory frame,
    in the same order as `timesteps`) -- a plain ndarray so it can be
    fps-resampled with data/video_io.py's resample_frames_by_fps just
    like an image frame array.
    """
    poses = np.stack([raw_pose_to_camera_pose(frame.pose).matrix for frame in trajectory.frames])
    timesteps = [frame.timestep for frame in trajectory.frames]
    return poses, timesteps
