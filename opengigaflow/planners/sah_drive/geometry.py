"""Vehicle history for the diffusion model, and its poses turned into drivable paths."""

from collections.abc import Iterable
from enum import IntEnum

import numpy as np

from ..layout import (
    LEARNED_POSE_INTERVAL_S,
    PLAN_COLUMNS,
    PLAN_ROWS,
    PLAN_XY,
    TICK_S,
    XY,
    Kinematics,
    PlanCol,
    PoseCol,
    heading_vector,
    wrap_heading,
)


class MotionCol(IntEnum):
    """Columns of the rear-axle motion, the history input of the diffusion model."""

    X = 0
    Y = 1
    YAW = 2
    VX = 3
    VY = 4
    AX = 5
    AY = 6


HISTORY_SAMPLES, HISTORY_INTERVAL_S = 5, 0.35  # sampling of the training data
HISTORY_TIMES_S = np.arange(1 - HISTORY_SAMPLES, 1, dtype=np.float64) * HISTORY_INTERVAL_S
HISTORY_TICKS = 15  # 1.4 s, now included
STANDING_MPS = 0.1  # below this speed a path carries no steering
PATH_CLOCK_TOLERANCE_S = 1e-5
AFTER_TIME = slice(PlanCol.TIME + 1, None)


def rear_axle_motion(kinematics: Kinematics, previous_yaw_rate_radps: float) -> np.ndarray:
    """MotionCol row of the rear axle, derived from the motion of the vehicle centre."""
    yaw, axle_m = kinematics["heading_rad"], kinematics["rear_axle_to_center_m"]
    yaw_rate = kinematics["yaw_rate_radps"]
    yaw_acceleration = (yaw_rate - previous_yaw_rate_radps) / TICK_S
    position = np.asarray(kinematics["native_local_xy"]) - axle_m * heading_vector(yaw)[0]
    velocity = (kinematics["speed_signed_mps"], -axle_m * yaw_rate)
    acceleration = (
        kinematics["accel_long_mps2"] + axle_m * yaw_rate**2,
        kinematics["accel_lat_mps2"] - axle_m * yaw_acceleration,
    )
    return np.r_[position, yaw, velocity, acceleration]


def model_history(motion: Iterable[np.ndarray]) -> np.ndarray:
    """Model input [HISTORY_SAMPLES, MotionCol]: the last 1.4 s relative to now."""
    rows = np.asarray(motion, dtype=np.float64)[-HISTORY_TICKS:].copy()
    if rows.shape != (HISTORY_TICKS, len(MotionCol)) or not np.isfinite(rows).all():
        raise ValueError("The rear-axle history is incomplete")
    rows[:, MotionCol.YAW] = np.unwrap(rows[:, MotionCol.YAW])
    clock = np.arange(1 - HISTORY_TICKS, 1) * TICK_S
    features = np.column_stack([np.interp(HISTORY_TIMES_S, clock, column) for column in rows.T])
    features -= features[-1].copy()
    rotation = _rotation(rows[-1, MotionCol.YAW])
    # The training data treats position, velocity and acceleration each as a pose relative to the current one.
    for pair in ([MotionCol.X, MotionCol.Y], [MotionCol.VX, MotionCol.VY], [MotionCol.AX, MotionCol.AY]):
        features[:, pair] = features[:, pair] @ rotation
    features[:, MotionCol.YAW] = wrap_heading(features[:, MotionCol.YAW])
    return features.astype(np.float32)


def drivable_paths(poses: np.ndarray, kinematics: Kinematics, hybrid_path: np.ndarray) -> np.ndarray:
    """Rear-axle poses as centre paths with one row per tick; height and first row come from the PDM-Hybrid path."""
    times = np.arange(PLAN_ROWS) * TICK_S
    if hybrid_path.shape != (PLAN_ROWS, PLAN_COLUMNS):
        raise ValueError(f"Expected a PDM-Hybrid path of {PLAN_ROWS} rows")
    if not np.allclose(hybrid_path[:, PlanCol.TIME], times, atol=PATH_CLOCK_TOLERANCE_S, rtol=0.0):
        raise ValueError(f"Expected a PDM-Hybrid path with {TICK_S} s steps")
    heading, axle_m = kinematics["heading_rad"], kinematics["rear_axle_to_center_m"]
    rotation = _rotation(heading)
    rear_origin = np.asarray(kinematics["native_local_xy"]) - axle_m * heading_vector(heading)[0]
    poses = np.asarray(poses, dtype=np.float64)
    poses = np.concatenate((np.zeros((len(poses), 1, len(PoseCol))), poses), axis=1)
    coarse_times = np.arange(poses.shape[1]) * LEARNED_POSE_INTERVAL_S
    paths = np.broadcast_to(hybrid_path, (len(poses), *hybrid_path.shape)).copy()
    paths[:, :, PlanCol.TIME] = times
    for path, candidate in zip(paths, poses, strict=True):
        fine = np.column_stack([np.interp(times, coarse_times, column) for column in candidate.T])
        yaw = heading + fine[:, PoseCol.HEADING]
        unit = heading_vector(yaw)
        center = fine[:, XY] @ rotation.T + rear_origin + axle_m * unit
        speed = np.sum(np.gradient(center, TICK_S, axis=0) * unit, axis=1)
        divisor = np.where(np.abs(speed) > STANDING_MPS, speed, np.inf)
        steering = np.arctan(kinematics["wheelbase_m"] * np.gradient(yaw, TICK_S) / divisor)
        path[:, PLAN_XY], path[:, PlanCol.HEADING] = center, yaw
        path[:, PlanCol.SPEED], path[:, PlanCol.STEERING] = speed, steering
    paths[:, 0] = hybrid_path[0]
    return paths


def aged_path(path: np.ndarray, age_ticks: int, hybrid_path: np.ndarray) -> np.ndarray:
    """The path as seen age_ticks after it was planned. The missing end continues straight at constant speed."""
    if age_ticks == 0:
        return path
    result = hybrid_path.copy()
    result[:-age_ticks, AFTER_TIME] = path[age_ticks:, AFTER_TIME]
    result[-age_ticks:, AFTER_TIME] = path[-1, AFTER_TIME]
    extra_m = np.arange(1, age_ticks + 1)[:, None] * TICK_S * path[-1, PlanCol.SPEED]
    result[-age_ticks:, PLAN_XY] += extra_m * heading_vector(path[-1, PlanCol.HEADING])
    result[0] = hybrid_path[0]
    return result


def blend_paths(first: np.ndarray, second: np.ndarray, weight: float, axle_m: float) -> np.ndarray:
    """Weighted mean of two centre paths, taken at the rear axle. weight 1 returns the second path."""
    if weight == 1:
        return second
    result = first + weight * (second - first)
    first_yaw, second_yaw = first[:, PlanCol.HEADING], second[:, PlanCol.HEADING]
    yaw = first_yaw + weight * wrap_heading(second_yaw - first_yaw)
    first_rear = first[:, PLAN_XY] - axle_m * heading_vector(first_yaw)
    second_rear = second[:, PLAN_XY] - axle_m * heading_vector(second_yaw)
    result[:, PLAN_XY] = first_rear + weight * (second_rear - first_rear) + axle_m * heading_vector(yaw)
    result[:, PlanCol.HEADING] = yaw
    result[0] = first[0]
    return result


def _rotation(yaw: float) -> np.ndarray:
    """Matrix whose product with row vectors on the left turns world directions into the frame at this yaw."""
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array([[cosine, -sine], [sine, cosine]])
