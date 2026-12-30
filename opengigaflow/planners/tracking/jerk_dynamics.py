"""NumPy copy of the engine's 0.1 s jerk bicycle model, and its one-step inverse."""

import math

import numpy as np

from ..layout import STATE_COLUMNS, TICK_S, StateCol, wrap_heading
from ..native import binding


DT_S = np.float32(TICK_S)
JERK_FORWARD_MPS3 = binding.JERK_LONG_FORWARD
JERK_BRAKE_MPS3 = binding.JERK_LONG_BRAKE
JERK_LATERAL_MPS3 = binding.JERK_LAT_MAX
ACCEL_MAX_MPS2 = binding.ACCEL_LONG_MAX
ACCEL_MIN_MPS2 = binding.ACCEL_LONG_MIN
ACCEL_LATERAL_LIMIT_MPS2 = binding.ACCEL_LAT_MAX
SPEED_MIN_MPS = binding.MAX_BACKWARD_SPEED
STEERING_LIMIT_RAD = binding.MAX_STEERING_ANGLE_RAD
STEERING_RATE_RADPS = binding.MAX_STEERING_RATE_RADPS
STANDSTILL_SPEED_MPS = binding.STANDSTILL_SPEED_EPSILON_MPS
MIN_STEERING_SPEED_MPS = 1.0  # the engine's floor of the speed that turns lateral acceleration into steering
STRAIGHT_LIMIT = 1e-5  # the engine drives a straight line below this curvature (1/m) or turn (rad)


def positive_float32(value: float, name: str) -> np.float32:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a positive finite scalar")
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return np.float32(value)


def step_jerk(
    state: np.ndarray,
    action: np.ndarray,
    wheelbase_m: float,
    *,
    max_speed_mps: float,
    c_throttle: float = 1.0,
    c_steer: float = 1.0,
    c_acc: float = 1.0,
    standstill_deadband_mps3: float = 0.0,
) -> np.ndarray:
    """Advance [x, y, heading, speed, long. accel, lat. accel, steering] by one tick, in float32."""
    state = np.asarray(state, np.float32)
    action = np.asarray(action, np.float32)
    if state.shape != (STATE_COLUMNS,) or action.shape != (2,):
        raise ValueError(f"Expected state[{STATE_COLUMNS}] and action[2]")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("State and action must be finite")
    if (np.abs(action) > 1).any():
        raise ValueError("A normalized jerk command must lie in [-1, 1]")
    wheelbase = positive_float32(wheelbase_m, "wheelbase_m")
    x, y, heading, speed, accel_long, accel_lat, steering = state
    next_speed, next_long, stopped = _longitudinal(
        *(speed, accel_long, action[0], positive_float32(max_speed_mps, "max_speed_mps")),
        *(positive_float32(c_throttle, "c_throttle"), positive_float32(c_acc, "c_acc")),
        standstill_deadband_mps3,
    )
    next_lat = accel_lat + positive_float32(c_steer, "c_steer") * action[1] * np.float32(JERK_LATERAL_MPS3) * DT_S
    limited_lat = np.clip(next_lat, -ACCEL_LATERAL_LIMIT_MPS2, ACCEL_LATERAL_LIMIT_MPS2)
    next_lat = np.where(accel_lat * next_lat < 0, 0, limited_lat)
    next_lat = np.where(stopped, 0, next_lat)
    next_steering = _steering(steering, next_lat, next_speed, wheelbase)
    curvature = np.tan(next_steering) / wheelbase
    distance = np.float32(0.5) * (next_speed + speed) * DT_S
    turn = distance * curvature
    straight = (abs(curvature) < STRAIGHT_LIMIT) | (abs(turn) < STRAIGHT_LIMIT)
    divisor = np.where(straight, 1, curvature)
    forward = np.where(straight, distance, np.sin(turn) / divisor)
    left = np.where(straight, 0, (1 - np.cos(turn)) / divisor)
    cosine, sine = np.cos(heading), np.sin(heading)
    return np.stack(
        (
            x + forward * cosine - left * sine,
            y + forward * sine + left * cosine,
            *(wrap_heading(heading + turn), next_speed, next_long),
            *(next_speed * next_speed * curvature, next_steering),
        ),
        axis=-1,
    ).astype(np.float32)


def _longitudinal(
    speed: np.float32,
    accel: np.float32,
    command: np.float32,
    max_speed: np.float32,
    throttle_scale: np.float32,
    accel_scale: np.float32,
    deadband: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    jerk = np.where(command < 0, command * np.float32(JERK_BRAKE_MPS3), command * np.float32(JERK_FORWARD_MPS3))
    jerk = np.where((abs(speed) < STANDSTILL_SPEED_MPS) & (abs(jerk) < deadband), 0, jerk)
    next_accel = accel + throttle_scale * jerk * DT_S
    limited = np.clip(next_accel, ACCEL_MIN_MPS2, np.float32(ACCEL_MAX_MPS2) * accel_scale)
    next_accel = np.where(accel * next_accel < 0, 0, limited)
    next_speed = speed + np.float32(0.5) * (next_accel + accel) * DT_S
    stopped = speed * next_speed < 0
    next_speed = np.where(stopped, 0, np.clip(next_speed, SPEED_MIN_MPS, max_speed))
    return next_speed, np.where(stopped, 0, next_accel), stopped


def _steering(steering: np.float32, lateral_accel: np.ndarray, speed: np.ndarray, wheelbase: np.float32) -> np.ndarray:
    effective_speed = np.maximum(abs(speed), np.float32(MIN_STEERING_SPEED_MPS))
    requested = np.arctan(lateral_accel / (effective_speed * effective_speed) * wheelbase)
    change = np.clip(
        requested - steering, np.float32(-STEERING_RATE_RADPS) * DT_S, np.float32(STEERING_RATE_RADPS) * DT_S
    )
    return np.clip(steering + change, -STEERING_LIMIT_RAD, STEERING_LIMIT_RAD)


def command_for(
    state: np.ndarray,
    accel_mps2: float,
    steering_rate_radps: float,
    wheelbase_m: float,
    *,
    max_speed_mps: float,
    c_throttle: float,
    c_steer: float,
    c_acc: float,
) -> np.ndarray:
    """Normalized jerk command that reaches the requested acceleration and steering after one tick."""
    state = np.asarray(state, np.float32)
    accel_long, accel_lat, steering = map(float, state[StateCol.ACCEL_LONG : StateCol.STEERING + 1])
    jerk = (float(accel_mps2) - accel_long) / (c_throttle * TICK_S)
    longitudinal = float(np.clip(jerk / (JERK_FORWARD_MPS3 if jerk >= 0 else JERK_BRAKE_MPS3), -1, 1))
    limits = {"max_speed_mps": max_speed_mps, "c_throttle": c_throttle, "c_steer": c_steer, "c_acc": c_acc}
    after = step_jerk(state, np.asarray([longitudinal, 0.0], np.float32), wheelbase_m, **limits)
    effective_speed = max(abs(float(after[StateCol.SPEED])), MIN_STEERING_SPEED_MPS)
    target_steering = float(
        np.clip(steering + float(steering_rate_radps) * TICK_S, -STEERING_LIMIT_RAD, STEERING_LIMIT_RAD)
    )
    required_lateral = np.tan(target_steering) * effective_speed**2 / wheelbase_m
    lateral = (required_lateral - accel_lat) / (c_steer * JERK_LATERAL_MPS3 * TICK_S)
    return np.asarray([longitudinal, float(np.clip(lateral, -1, 1))], np.float32)
