"""Keep a learned path from driving faster than the native PDM-Closed plan allows."""

import numpy as np

from ..layout import PLAN_XY, PlanCol
from .retime import arc_support


def native_speed_cap(native: np.ndarray, query_m: np.ndarray) -> np.ndarray:
    """Highest speed the native plan still reaches at or after each arc length; its final speed beyond its end."""
    arc, first, last = arc_support(native)
    support_m = arc[first]
    speed = np.abs(native[first, PlanCol.SPEED])
    speed[-1] = abs(native[last[-1], PlanCol.SPEED])
    still_ahead = np.maximum.accumulate(speed[::-1])[::-1]
    cap = np.interp(query_m, support_m, still_ahead)
    return np.where(query_m > support_m[-1], float(speed[-1]), cap)


def cap_speed(plan: np.ndarray, native: np.ndarray) -> np.ndarray:
    """Copy of the plan with its speed column lowered to the native cap. Positions and timing are untouched."""
    plan = np.asarray(plan, np.float64)
    native = np.asarray(native, np.float64)
    speed = plan[:, PlanCol.SPEED]
    cap = native_speed_cap(native, arc_support(plan)[0])
    same_path = np.array_equal(plan[:, PLAN_XY], native[:, PLAN_XY])
    if same_path and np.array_equal(speed, native[:, PlanCol.SPEED]):
        # The last moving row and the stopped row can share one point; an identical plan keeps its own speeds.
        cap = np.maximum(cap, np.abs(speed))
    result = plan.copy()
    capped = np.sign(speed) * np.minimum(np.abs(speed), cap)
    result[:, PlanCol.SPEED] = np.where(np.abs(speed) <= cap, speed, capped)
    return result
