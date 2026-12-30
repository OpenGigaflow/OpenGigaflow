"""Give a path a speed profile the vehicle can really follow. The path geometry is not changed."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

from ..layout import CLOCK_TOLERANCE_S, PLAN_COLUMNS, PLAN_XY, TICK_S, PlanCol
from .jerk_dynamics import (
    ACCEL_MAX_MPS2,
    ACCEL_MIN_MPS2,
    JERK_BRAKE_MPS3,
    JERK_FORWARD_MPS3,
    SPEED_MIN_MPS,
    STANDSTILL_SPEED_MPS,
    positive_float32,
)


Motion: TypeAlias = tuple[float, float]  # speed, acceleration
Stepper: TypeAlias = Callable[[Motion, float], Motion]

LATERAL_ACCEL_CAP_MPS2 = 3.0
ACCEL_CAP_SHARE = 0.9  # of the engine's acceleration limit
DECEL_CAP_MPS2 = 4.0
BACKWARD_DECEL_SHARE = 0.75  # of DECEL_CAP_MPS2 when a later slow point limits the speed before it
GRID_STEP_M = 0.5
CURVATURE_SMOOTHING_POINTS = 5
MIN_CURVATURE_PER_M = 1e-6
COINCIDENT_POINT_M = 1e-6
STOPPED_MPS = 1e-5
STOP_OVERSHOOT_M = 1e-4


@dataclass(frozen=True)
class SpeedEnvelope:
    """Highest allowed speed along the path."""

    grid_m: np.ndarray
    speed_mps: np.ndarray
    speed_squared: np.ndarray
    ends_stopped: bool

    def at(self, arc_m: float) -> float:
        # Interpolating squared speed on the last cell gives an arrival after a finite distance.
        if self.ends_stopped and len(self.grid_m) > 1 and arc_m >= self.grid_m[-2]:
            return float(np.sqrt(np.interp(arc_m, self.grid_m[-2:], self.speed_squared[-2:])))
        return float(np.interp(arc_m, self.grid_m, self.speed_mps))


def arc_support(plan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arc length of every row, and the first and last row of each group of coincident points."""
    xy = np.asarray(plan, np.float64)[:, PLAN_XY]
    lengths = np.hypot(*np.diff(xy, axis=0).T)
    joined = lengths <= COINCIDENT_POINT_M
    arc = np.r_[0.0, np.cumsum(np.where(joined, 0.0, lengths))]
    first = np.flatnonzero(np.r_[True, ~joined])
    last = np.r_[first[1:] - 1, len(arc) - 1]
    return arc, first, last


def longitudinal_stepper(max_speed_mps: float, c_throttle: float, c_acc: float, deadband_mps3: float) -> Stepper:
    """Scalar version of the engine's forward motion: (speed, accel), command -> (speed, accel). Never reverses."""
    speed_limit = float(positive_float32(max_speed_mps, "max_speed_mps"))
    throttle = float(positive_float32(c_throttle, "c_throttle"))
    accel_limit = float(np.float32(ACCEL_MAX_MPS2) * positive_float32(c_acc, "c_acc"))
    if not math.isfinite(deadband_mps3) or deadband_mps3 < 0.0:
        raise ValueError("standstill_deadband_mps3 must be finite and nonnegative")
    dt = float(np.float32(TICK_S))
    rounded = np.float32

    def step(motion: Motion, command: float) -> Motion:
        speed, accel = motion
        command = float(rounded(command))
        jerk = float(rounded(command * (JERK_BRAKE_MPS3 if command < 0.0 else JERK_FORWARD_MPS3)))
        if abs(speed) < STANDSTILL_SPEED_MPS and abs(jerk) < deadband_mps3:
            jerk = 0.0
        next_accel = accel + throttle * jerk * dt
        crosses_zero = accel * next_accel < 0.0
        next_accel = 0.0 if crosses_zero else min(max(next_accel, ACCEL_MIN_MPS2), accel_limit)
        next_speed = speed + 0.5 * (next_accel + accel) * dt
        if speed * next_speed < 0.0:
            return 0.0, 0.0
        next_speed = float(rounded(min(max(next_speed, SPEED_MIN_MPS), speed_limit)))
        return (0.0, 0.0) if next_speed < 0.0 else (next_speed, float(rounded(next_accel)))

    return step


def path_curvature(grid_m: np.ndarray, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
    if len(grid_m) < 3:
        return np.zeros_like(grid_m)
    heading = np.unwrap(np.arctan2(np.gradient(y_m, grid_m), np.gradient(x_m, grid_m)))
    curvature = np.gradient(heading, grid_m)
    width = CURVATURE_SMOOTHING_POINTS
    padded = np.pad(curvature, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")[: len(grid_m)]


def speed_envelope(
    plan: np.ndarray, support_m: np.ndarray, first: np.ndarray, last: np.ndarray, max_speed_mps: float
) -> SpeedEnvelope:
    """Lowest of: planned speed still ahead, curve speed, speed limit, and what later braking allows."""
    length_m = float(support_m[-1])
    planned = np.abs(plan[first, PlanCol.SPEED]).copy()
    planned[-1] = abs(plan[last[-1], PlanCol.SPEED])
    cells = max(1, int(np.ceil(length_m / GRID_STEP_M)))
    grid = np.linspace(0.0, length_m, cells + 1) if length_m else np.zeros(1)
    x_m, y_m = (np.interp(grid, support_m, plan[first, column]) for column in (PlanCol.X, PlanCol.Y))
    curvature = path_curvature(grid, x_m, y_m)
    curve_speed = np.sqrt(LATERAL_ACCEL_CAP_MPS2 / np.maximum(np.abs(curvature), MIN_CURVATURE_PER_M))
    planned_ahead = np.maximum.accumulate(np.interp(grid, support_m, planned)[::-1])[::-1]
    speed = np.minimum.reduce([planned_ahead, curve_speed, np.full_like(grid, max_speed_mps)])
    decel = BACKWARD_DECEL_SHARE * DECEL_CAP_MPS2
    for i in range(len(grid) - 2, -1, -1):
        speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * decel * (grid[i + 1] - grid[i])))
    return SpeedEnvelope(grid, speed, np.square(speed), planned[-1] < STOPPED_MPS)


def follow_envelope(
    envelope: SpeedEnvelope,
    step: Stepper,
    start: Motion,
    ticks: int,
    *,
    max_speed_mps: float,
    c_throttle: float,
    c_acc: float,
) -> tuple[list[float], list[float], list[Motion]]:
    """Drive the envelope. Returns travelled arc, speed and motion per tick."""
    accel_cap = ACCEL_CAP_SHARE * ACCEL_MAX_MPS2 * c_acc
    arcs, motions = [0.0], [start]
    for _ in range(ticks):
        speed, accel = motions[-1]
        target = envelope.at(arcs[-1] + speed * TICK_S)
        next_accel = min(max(2.0 * (target - speed) / TICK_S - accel, -DECEL_CAP_MPS2), accel_cap)
        if speed >= max_speed_mps and target >= max_speed_mps:
            next_accel = 0.0
        change = next_accel - accel
        jerk_limit = JERK_BRAKE_MPS3 if change < 0.0 else JERK_FORWARD_MPS3
        command = min(max(change / (jerk_limit * c_throttle * TICK_S), -1.0), 1.0)
        motions.append(step(motions[-1], command))
        arcs.append(arcs[-1] + 0.5 * (speed + motions[-1][0]) * TICK_S)
    return arcs, [motion[0] for motion in motions], motions


def brake_from(tick: int, arcs: list[float], motions: list[Motion], step: Stepper) -> tuple[list[float], list[float]]:
    """Arc and speed of the remaining ticks under full braking from the given tick."""
    motion, arc = motions[tick], arcs[tick]
    speed = motion[0]
    tail_arcs, tail_speeds = [], []
    for _ in range(tick + 1, len(arcs)):
        if speed or motion[1] > 0.0:
            motion = step(motion, -1.0)
        arc += 0.5 * (speed + motion[0]) * TICK_S
        speed = motion[0]
        tail_arcs.append(arc)
        tail_speeds.append(speed)
    return tail_arcs, tail_speeds


def latest_safe_stop(
    arcs: list[float], motions: list[Motion], step: Stepper, length_m: float
) -> tuple[int, tuple[list[float], list[float]]] | None:
    """Latest tick from which full braking still stops on the path, with its tail; None if it is already too late."""

    def stops_on_path(tail: tuple[list[float], list[float]]) -> bool:
        return tail[0][-1] <= length_m + STOP_OVERSHOOT_M and tail[1][-1] <= STOPPED_MPS

    best = brake_from(0, arcs, motions, step)
    if not stops_on_path(best):
        return None
    low, high = 0, len(arcs) - 1
    for _ in range(len(arcs).bit_length()):
        if high - low <= 1:
            break
        middle = (low + high) // 2
        tail = brake_from(middle, arcs, motions, step)
        if stops_on_path(tail):
            low, best = middle, tail
        else:
            high = middle
    return low, best


def resample(
    plan: np.ndarray, support_m: np.ndarray, first: np.ndarray, arcs: list[float], speeds: list[float]
) -> np.ndarray:
    """Read the path again at the new arc lengths. Beyond its end the vehicle keeps going straight."""
    result = plan.copy()
    for column in (PlanCol.X, PlanCol.Y, PlanCol.Z, PlanCol.STEERING):
        result[:, column] = np.interp(arcs, support_m, plan[first, column])
    result[:, PlanCol.HEADING] = np.interp(arcs, support_m, np.unwrap(plan[first, PlanCol.HEADING]))
    sign = -1.0 if plan[0, PlanCol.SPEED] < 0.0 else 1.0
    result[:, PlanCol.SPEED] = np.asarray(speeds) * sign
    if len(first) >= 2:
        direction = (plan[first[-1], PLAN_XY] - plan[first[-2], PLAN_XY]) / (support_m[-1] - support_m[-2])
    else:
        heading = plan[0, PlanCol.HEADING]
        direction = sign * np.array([np.cos(heading), np.sin(heading)])
    result[:, PLAN_XY] += np.maximum(np.asarray(arcs) - float(support_m[-1]), 0.0)[:, None] * direction
    result[0] = plan[0]
    return result


def retime(
    plan: np.ndarray,
    speed_mps: float,
    accel_mps2: float,
    *,
    max_speed_mps: float,
    c_throttle: float = 1.0,
    c_acc: float = 1.0,
    standstill_deadband_mps3: float = 0.0,
) -> tuple[np.ndarray, int | None]:
    """Return (retimed plan, tick from which the vehicle brakes fully or None)."""
    plan = np.asarray(plan, np.float64)
    clock = np.arange(len(plan)) * TICK_S
    if plan.ndim != 2 or plan.shape[1] != PLAN_COLUMNS or len(plan) < 2 or not np.isfinite(plan).all():
        raise ValueError("Expected a finite plan with one row per tick and at least two rows")
    if not np.allclose(plan[:, PlanCol.TIME], clock, rtol=0, atol=CLOCK_TOLERANCE_S):
        raise ValueError(f"Expected a plan sampled every {TICK_S} s")
    arc, first, last = arc_support(plan)
    support_m = arc[first]
    length_m = float(support_m[-1])
    envelope = speed_envelope(plan, support_m, first, last, max_speed_mps)
    # Distance along the plan never decreases, so a reversing vehicle is described by its mirrored motion.
    start = (float(np.float32(abs(speed_mps))), float(np.float32(accel_mps2 if speed_mps >= 0.0 else -accel_mps2)))
    if not all(map(math.isfinite, start)):
        raise ValueError("State must be finite")
    step = longitudinal_stepper(max_speed_mps, c_throttle, c_acc, standstill_deadband_mps3)
    limits = {"max_speed_mps": max_speed_mps, "c_throttle": c_throttle, "c_acc": c_acc}
    arcs, speeds, motions = follow_envelope(envelope, step, start, len(plan) - 1, **limits)
    stop_brake_tick = None
    if envelope.ends_stopped and (arcs[-1] > length_m + STOP_OVERSHOOT_M or speeds[-1] > STOPPED_MPS):
        safe = latest_safe_stop(arcs, motions, step, length_m)
        if safe is not None:
            tick, (arcs[tick + 1 :], speeds[tick + 1 :]) = safe
            stop_brake_tick = tick + 1
    return resample(plan, support_m, first, arcs, speeds), stop_brake_tick
