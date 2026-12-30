"""Join the native plan of the first 2 s with the learned poses after it."""

import numpy as np
from numpy.typing import ArrayLike

from ..layout import CLOCK_TOLERANCE_S, PLAN_POSE, XY, PlanCol, PoseCol, heading_vector
from .features import FUTURE_TIMES_S
from .poses import interpolate_poses, shift_along_heading


NATIVE_PREFIX_S = 2.0  # correction_horizon of the released PDM-Hybrid
MIN_STEERING_SPEED_MPS = 1e-6


def fuse(native: np.ndarray, learned_rear: ArrayLike, rear_axle_to_center_m: float) -> np.ndarray:
    """learned_rear holds world poses of the rear axle at FUTURE_TIMES_S."""
    learned = np.asarray(learned_rear, dtype=np.float64)
    if learned.shape != (len(FUTURE_TIMES_S), len(PoseCol)) or not np.isfinite(learned).all():
        raise ValueError(f"Expected {len(FUTURE_TIMES_S)} finite learned poses")
    clock = native[:, PlanCol.TIME]
    prefix = int(np.searchsorted(clock, NATIVE_PREFIX_S + CLOCK_TOLERANCE_S, side="right"))
    later = FUTURE_TIMES_S > NATIVE_PREFIX_S
    # nuPlan interpolates rear-axle poses and derives the centre afterwards, so the join happens at the rear axle.
    native_rear = shift_along_heading(native[:prefix, PLAN_POSE], -rear_axle_to_center_m)
    times = np.r_[clock[:prefix], FUTURE_TIMES_S[later]]
    rear = interpolate_poses(times, np.concatenate([native_rear, learned[later]], axis=0), clock)
    center = shift_along_heading(rear, rear_axle_to_center_m)
    result = native.copy()
    result[prefix:, PLAN_POSE] = center[prefix:]
    heading = center[:, PoseCol.HEADING]
    velocity = np.gradient(center[:, XY], clock, axis=0, edge_order=2)
    speed = np.sum(velocity * heading_vector(heading), axis=1)
    yaw_rate = np.gradient(np.unwrap(heading), clock, edge_order=2)
    wheelbase_m = 2 * rear_axle_to_center_m
    steering = np.arctan2(wheelbase_m * yaw_rate, np.maximum(np.abs(speed), MIN_STEERING_SPEED_MPS))
    result[prefix:, PlanCol.SPEED], result[prefix:, PlanCol.STEERING] = speed[prefix:], steering[prefix:]
    return result
