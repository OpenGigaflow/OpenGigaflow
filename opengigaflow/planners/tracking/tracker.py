"""Path tracker: retime the plan, run the tuPlan LQR for one step, convert the result to a jerk command."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from opengigaflow.planners.third_party.tuplan_garage import BatchLQRTracker, SimulationIteration, StateIndex, Vehicle

from ..layout import PLAN_XY, PlanCol, StateCol
from .jerk_dynamics import command_for
from .retime import retime
from .speed_cap import cap_speed


@dataclass(frozen=True)
class Tracking:
    action: np.ndarray
    reference: np.ndarray
    stop_brake_tick: int | None


def to_local(plan: np.ndarray, origin_xy: Sequence[float]) -> np.ndarray:
    """Shift a world-frame plan into the engine's local frame."""
    plan = np.asarray(plan, np.float64).copy()
    plan[:, PLAN_XY] -= np.asarray(origin_xy, np.float64)
    return plan


def track_path(
    state: np.ndarray,
    plan: np.ndarray,
    wheelbase_m: float,
    limits: dict[str, float],
    *,
    speed_cap_plan: np.ndarray | None = None,
    standstill_deadband_mps3: float = 0.0,
) -> Tracking:
    """Command that follows the plan. speed_cap_plan is the native plan whose speeds may not be exceeded."""
    if speed_cap_plan is not None:
        plan = cap_speed(plan, speed_cap_plan)
    reference, stop_brake_tick = retime(
        *(plan, state[StateCol.SPEED], state[StateCol.ACCEL_LONG]),
        max_speed_mps=limits["max_speed_mps"],
        c_throttle=limits["c_throttle"],
        c_acc=limits["c_acc"],
        standstill_deadband_mps3=standstill_deadband_mps3,
    )
    accel, steering_rate = _lqr_step(state, reference, wheelbase_m)
    return Tracking(command_for(state, accel, steering_rate, wheelbase_m, **limits), reference, stop_brake_tick)


def _lqr_step(state: np.ndarray, reference: np.ndarray, wheelbase_m: float) -> np.ndarray:
    size = StateIndex.size()
    proposal = np.zeros((1, len(reference), size), np.float64)
    proposal[0, :, StateIndex.X] = reference[:, PlanCol.X]
    proposal[0, :, StateIndex.Y] = reference[:, PlanCol.Y]
    proposal[0, :, StateIndex.HEADING] = reference[:, PlanCol.HEADING]
    initial = np.zeros((1, size), np.float64)
    initial[0, StateIndex.X], initial[0, StateIndex.Y] = state[StateCol.X], state[StateCol.Y]
    initial[0, StateIndex.HEADING] = state[StateCol.HEADING]
    initial[0, StateIndex.VELOCITY_X] = state[StateCol.SPEED]
    initial[0, StateIndex.ACCELERATION_X] = state[StateCol.ACCEL_LONG]
    initial[0, StateIndex.STEERING_ANGLE] = state[StateCol.STEERING]
    tracker = BatchLQRTracker(vehicle=Vehicle(wheelbase_m))
    tracker.update(proposal)
    return tracker.track_trajectory(SimulationIteration(0), SimulationIteration(1), initial)[0]
