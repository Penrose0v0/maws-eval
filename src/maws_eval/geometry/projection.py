"""Projection utilities for RPE.

Builds 3x4 projection matrices from CameraIntrinsics/CameraPose
(P = K @ T_w2c[:3, :], per docs/RPE_SPEC.md), triangulates matched pixel
correspondences into 3D world points, and reprojects them back into
image space.
"""

import cv2
import numpy as np


def world_to_camera_matrix(camera_pose_matrix: np.ndarray) -> np.ndarray:
    """Invert a T_c2w (camera-to-world) 4x4 matrix into T_w2c."""
    return np.linalg.inv(camera_pose_matrix)


def build_projection_matrix(K: np.ndarray, camera_pose_matrix: np.ndarray) -> np.ndarray:
    """P = K @ T_w2c[:3, :], per docs/RPE_SPEC.md."""
    T_w2c = world_to_camera_matrix(camera_pose_matrix)
    return K @ T_w2c[:3, :]


def triangulate_points(P_a: np.ndarray, P_b: np.ndarray, points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """Triangulate matched pixel coordinates into 3D world points.

    points_a/points_b: [N, 2] pixel coordinates, P_a/P_b: [3, 4]
    projection matrices. Returns [N, 3] world points.
    """
    points_4d_h = cv2.triangulatePoints(P_a, P_b, points_a.T, points_b.T)  # [4, N]
    return (points_4d_h[:3] / points_4d_h[3]).T


def project_points(P: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    """Project [N, 3] world points into pixel coordinates via P [3, 4]."""
    points_h = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=1)  # [N, 4]
    proj_h = (P @ points_h.T).T  # [N, 3]
    return proj_h[:, :2] / proj_h[:, 2:3]


def camera_space_depth(camera_pose_matrix: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    """Z-coordinate of [N, 3] world points in this camera's local frame.

    Positive values are in front of the camera; used to filter
    triangulated points that ended up behind either camera.
    """
    T_w2c = world_to_camera_matrix(camera_pose_matrix)
    points_h = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=1)  # [N, 4]
    points_cam = (T_w2c @ points_h.T).T  # [N, 4]
    return points_cam[:, 2]
