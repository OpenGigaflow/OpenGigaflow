"""Small SE(2) helpers for [x, y, heading] rows."""

import numpy as np

from ..layout import XY, PoseCol


def normalize_angle(angles: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angles), np.cos(angles))


def to_frame(origin: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Express world poses relative to the origin pose."""
    result = np.asarray(poses, dtype=np.float64).copy()
    result -= np.asarray(origin)
    cosine, sine = np.cos(origin[PoseCol.HEADING]), np.sin(origin[PoseCol.HEADING])
    result[:, XY] = result[:, XY] @ np.asarray([[cosine, -sine], [sine, cosine]])
    result[:, PoseCol.HEADING] = normalize_angle(result[:, PoseCol.HEADING])
    return result


def from_frame(origin: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Inverse of to_frame."""
    origin = np.asarray(origin)
    cosine, sine = np.cos(origin[PoseCol.HEADING]), np.sin(origin[PoseCol.HEADING])
    result = np.asarray(poses).astype(np.float64)
    result[:, XY] = result[:, XY] @ np.array([[cosine, sine], [-sine, cosine]]) + origin[XY]
    result[:, PoseCol.HEADING] = normalize_angle(result[:, PoseCol.HEADING] + origin[PoseCol.HEADING])
    return result


def shift_along_heading(poses: np.ndarray, distance_m: float) -> np.ndarray:
    """Move every pose along its own heading, for example from the rear axle to the vehicle centre."""
    result = np.asarray(poses, dtype=np.float64).copy()
    result[:, PoseCol.X] += distance_m * np.cos(result[:, PoseCol.HEADING])
    result[:, PoseCol.Y] += distance_m * np.sin(result[:, PoseCol.HEADING])
    return result


def interpolate_poses(times: np.ndarray, poses: np.ndarray, targets: np.ndarray) -> np.ndarray:
    times, targets = np.asarray(times, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    ordered = np.isfinite(times).all() and not np.any(np.diff(times) <= 0)
    if not ordered or times[0] > targets[0] or times[-1] < targets[-1]:
        raise ValueError("Pose interpolation needs increasing times that cover the requested range")
    position = np.column_stack([np.interp(targets, times, poses[:, column]) for column in (PoseCol.X, PoseCol.Y)])
    heading = normalize_angle(np.interp(targets, times, np.unwrap(poses[:, PoseCol.HEADING])))
    return np.column_stack([position, heading])
