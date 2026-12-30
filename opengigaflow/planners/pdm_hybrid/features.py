"""Inputs of the PDM-Offset model, built as in tuplan_garage (rear axle, 0.2 s history, 1 m centerline)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import savgol_filter

from ..layout import (
    CLOCK_TOLERANCE_S,
    LEARNED_POSE_INTERVAL_S,
    LEARNED_POSES,
    PLAN_COLUMNS,
    PLAN_HORIZON_S,
    PLAN_POSE,
    PLAN_ROWS,
    STATE_COLUMNS,
    TICK_S,
    XY,
    Kinematics,
    NativePlan,
    PlanCol,
    PoseCol,
    StateCol,
)
from .poses import interpolate_poses, shift_along_heading, to_frame


HISTORY_FRAMES = 21  # 2 s, now included
HISTORY_STRIDE = 2  # the model reads one frame every 0.2 s
CENTERLINE_POINTS = 120  # one per metre
FUTURE_TIMES_S = np.arange(1, LEARNED_POSES + 1, dtype=np.float64) * LEARNED_POSE_INTERVAL_S
# Savitzky-Golay filters and rounding of the nuPlan state history on which the released model was trained
ACCELERATION_WINDOW, ACCELERATION_ORDER = 8, 2
YAW_WINDOW, YAW_RATE_ORDER, YAW_ACCELERATION_ORDER = 5, 2, 3
FEATURE_DECIMALS = 8
START_TOLERANCE = 1e-4  # metres and radians between the plan's first row and the current pose
AXLE_TOLERANCE_M = 1e-7
MIN_CENTERLINE_STEP_M = 1e-8
CENTERLINE_START_M = 1e-5


def finite_array(value: ArrayLike, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array of shape {shape}")
    return array


@dataclass(frozen=True)
class HistoryFrame:
    """Vehicle centre at one tick: world pose and velocity, body-frame acceleration."""

    time_s: float
    pose: np.ndarray
    velocity_xy: np.ndarray
    acceleration_body: tuple[float, float]
    rear_axle_to_center_m: float

    @classmethod
    def from_native(cls, time_s: float, kinematics: Kinematics) -> "HistoryFrame":
        state = np.asarray(kinematics["state"], dtype=np.float64)
        if state.ndim != 1 or len(state) < STATE_COLUMNS or not np.isfinite(state).all():
            raise ValueError("Expected finite [x, y, heading, speed, long. accel, lat. accel, steering]")
        axle_m = float(kinematics["rear_axle_to_center_m"])
        if not np.isfinite(axle_m) or axle_m <= 0:
            raise ValueError("Expected a positive rear-axle offset")
        center = finite_array(kinematics["center_world_xyz"], (3,), "center_world_xyz")
        velocity = finite_array(kinematics["velocity_world_xy"], (2,), "velocity_world_xy")
        ax, ay = finite_array(kinematics["acceleration_world_xy"], (2,), "acceleration_world_xy")
        heading = state[StateCol.HEADING]
        cosine, sine = np.cos(heading), np.sin(heading)
        acceleration = (float(ax * cosine + ay * sine), float(-ax * sine + ay * cosine))
        return cls(float(time_s), np.r_[center[XY], heading], velocity, acceleration, axle_m)


@dataclass(frozen=True)
class ModelInput:
    """Named inputs of the PDM-Offset model, and the current rear axle: the origin of its inputs and outputs."""

    features: dict[str, np.ndarray]
    rear_axle_pose: np.ndarray
    rear_axle_to_center_m: float


def validate_plan(plan: NativePlan) -> np.ndarray:
    trajectory = np.asarray(plan["trajectory"], dtype=np.float64)
    if trajectory.shape != (PLAN_ROWS, PLAN_COLUMNS) or not np.isfinite(trajectory).all():
        raise ValueError(f"Expected {PLAN_ROWS} finite plan rows")
    clock = trajectory[:, PlanCol.TIME]
    if abs(clock[0]) > CLOCK_TOLERANCE_S or not np.allclose(np.diff(clock), TICK_S, atol=CLOCK_TOLERANCE_S):
        raise ValueError(f"Expected a plan that starts now and has {TICK_S} s steps")
    if clock[-1] < PLAN_HORIZON_S - CLOCK_TOLERANCE_S:
        raise ValueError(f"Expected a plan of {PLAN_HORIZON_S} s")
    return trajectory


def build_model_input(history: list[HistoryFrame], plan: NativePlan) -> ModelInput:
    """History, native plan and centerline as the model expects them. The plan must have a full centerline."""
    trajectory = validate_plan(plan)
    _check_history(history, trajectory)
    axle_m = history[-1].rear_axle_to_center_m
    sampled = history[::HISTORY_STRIDE]
    centers = np.asarray([frame.pose for frame in sampled])
    rear = shift_along_heading(centers, -axle_m)
    current = rear[-1]
    yaw_rate, yaw_acceleration = _yaw_derivatives(sampled, centers[:, PoseCol.HEADING])
    acceleration = np.asarray([frame.acceleration_body for frame in sampled])
    acceleration = savgol_filter(acceleration, ACCELERATION_WINDOW, ACCELERATION_ORDER, axis=0).round(FEATURE_DECIMALS)
    planned_rear = shift_along_heading(trajectory[:, PLAN_POSE], -axle_m)
    centerline = sample_centerline(plan["centerline_world_se2"], current)
    features = {
        "ego_position": to_frame(current, rear),
        "ego_velocity": np.column_stack([_body_velocity(sampled, centers[:, PoseCol.HEADING]), yaw_rate]),
        "ego_acceleration": np.column_stack([acceleration, yaw_acceleration]),
        "planner_centerline": to_frame(current, centerline),
        "planner_trajectory": to_frame(
            current, interpolate_poses(trajectory[:, PlanCol.TIME], planned_rear, FUTURE_TIMES_S)
        ),
    }
    return ModelInput({name: value.astype(np.float32) for name, value in features.items()}, current, axle_m)


def _check_history(history: list[HistoryFrame], trajectory: np.ndarray) -> None:
    if len(history) != HISTORY_FRAMES:
        raise ValueError(f"Expected {HISTORY_FRAMES} observed frames")
    if not np.allclose(np.diff([frame.time_s for frame in history]), TICK_S, atol=CLOCK_TOLERANCE_S):
        raise ValueError(f"Expected consecutive {TICK_S} s frames")
    offsets = np.asarray([frame.rear_axle_to_center_m for frame in history])
    if not np.allclose(offsets, offsets[-1], atol=AXLE_TOLERANCE_M, rtol=0):
        raise ValueError("The vehicle geometry changed within the history")
    if not np.allclose(trajectory[0, PLAN_POSE], history[-1].pose, atol=START_TOLERANCE, rtol=0):
        raise ValueError("The plan does not start at the current pose")


def _body_velocity(frames: list[HistoryFrame], headings: np.ndarray) -> np.ndarray:
    velocity = np.asarray([frame.velocity_xy for frame in frames])
    cosine, sine = np.cos(headings), np.sin(headings)
    forward = velocity[:, 0] * cosine + velocity[:, 1] * sine
    return np.column_stack([forward, -velocity[:, 0] * sine + velocity[:, 1] * cosine])


def _yaw_derivatives(frames: list[HistoryFrame], headings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    turns = np.r_[0.0, np.cumsum(np.round(np.diff(headings) / (2 * np.pi)))]
    unwrapped = headings - 2 * np.pi * turns
    step_s = np.diff(np.asarray([frame.time_s for frame in frames])).mean()
    rate = savgol_filter(unwrapped, YAW_WINDOW, YAW_RATE_ORDER, deriv=1, delta=step_s)
    acceleration = savgol_filter(unwrapped, YAW_WINDOW, YAW_ACCELERATION_ORDER, deriv=2, delta=step_s)
    return rate.round(FEATURE_DECIMALS), acceleration.round(FEATURE_DECIMALS)


def sample_centerline(route: ArrayLike, current_rear: np.ndarray) -> np.ndarray:
    """One pose per metre of the route, from the point nearest to the rear axle."""
    route = np.asarray(route, dtype=np.float64)
    if route.ndim != 2 or len(route) < 2 or route.shape[1] != len(PoseCol) or not np.isfinite(route).all():
        raise ValueError("Expected a finite centerline with at least two poses")
    delta = np.diff(route[:, XY], axis=0)
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= MIN_CENTERLINE_STEP_M):
        raise ValueError("The centerline holds repeated points")
    share = np.clip(np.sum((current_rear[XY] - route[:-1, XY]) * delta, axis=1) / length**2, 0, 1)
    nearest = route[:-1, XY] + share[:, None] * delta
    segment = int(np.argmin(np.sum((nearest - current_rear[XY]) ** 2, axis=1)))
    progress = np.concatenate([[0.0], np.cumsum(length)])
    start = progress[segment] + share[segment] * length[segment]
    wanted = np.clip(start + np.arange(CENTERLINE_POINTS), CENTERLINE_START_M, progress[-1])
    return interpolate_poses(progress, route, wanted)
