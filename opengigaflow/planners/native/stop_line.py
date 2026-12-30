"""Native PDM-Closed plans that remember yellow-light decisions, and the final stop-line check."""

import numpy as np

from ..layout import PLAN_ROWS, NativePlan
from ..tracking.tracker import Tracking
from . import binding
from .drive import PlannerDrive
from .library import address, native_library


NO_LIGHT = -1


def query_plan(env: PlannerDrive, agent: int, yellow_decisions: dict) -> NativePlan:
    """Plan PLAN_HORIZON_S ahead. yellow_decisions is the vehicle's own stop-or-go memory and is updated in place."""
    plan = env.get_pdm_plan(agent, yellow_decisions=yellow_decisions)
    if plan["valid"]:

        def lateral_proposal(offset: int) -> NativePlan:
            # Alternatives read the memory but must not change it.
            return env.get_pdm_plan(agent, yellow_decisions=yellow_decisions.copy(), lateral_idx=offset)

        plan["_lateral_proposal"] = lateral_proposal
    return plan


def enforce_stop(
    env: PlannerDrive,
    agent: int,
    plan: NativePlan,
    action: np.ndarray,
    tracking: Tracking | None,
    native_local: np.ndarray | None,
) -> tuple[np.ndarray, str | None]:
    """Replace a command that would cross a stop line the plan must respect. Returns (command, reason or None)."""
    if plan["stop_light_idx"] == NO_LIGHT:
        return action, None
    first = np.ascontiguousarray(action, np.float32)
    braking = np.empty(2, np.float32)
    reference = tracking.reference if tracking else None
    path = None if reference is None else np.ascontiguousarray(reference, np.float64)
    native = None if native_local is None else np.ascontiguousarray(native_local, np.float64)
    result = native_library().project_stop_line_command(
        *(env.world, agent, plan["stop_light_idx"], address(path), address(native)),
        *(PLAN_ROWS if path is None else len(path), address(first)),
        *((tracking.stop_brake_tick or 0) if tracking else 0, address(braking)),
    )
    if result == binding.STOP_COMMAND_CLEAR:
        return first, None
    if result == binding.STOP_COMMAND_UNAVAILABLE:
        # Without a projection the engine can still execute full longitudinal braking.
        moving = plan["speed_signed_mps"] > 0.0 or plan["accel_long_mps2"] > 0.0
        return np.array([-1.0 if moving else 0.0, first[1]], np.float32), "stop_projection_unavailable"
    return braking, "stop_brake_projected" if result == binding.STOP_COMMAND_FALLBACK else "stop_brake_unreachable"
