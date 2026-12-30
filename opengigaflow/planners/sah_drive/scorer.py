"""Score driven poses with the native scorer: 0 to 100 points and one violation mask per tick."""

import ctypes
from dataclasses import dataclass

import numpy as np

from ..layout import PLAN_COLUMNS
from ..native import binding
from ..native.drive import PlannerDrive
from ..native.execution import CHECK_TICKS
from ..native.library import address, native_library
from ..native.stop_line import NO_LIGHT


COLLISION, RED_LIGHT = binding.VIOLATION_COLLISION, binding.VIOLATION_SIGNAL
OFF_ROAD, OFF_ROUTE, REVERSE = binding.VIOLATION_EDGE, binding.VIOLATION_ROUTE, binding.VIOLATION_REVERSE
LIGHT_CLEAR = binding.SIGNAL_CLEAR
NEAR_TICKS, FAR_TICKS = CHECK_TICKS, 40  # scored horizons: the checked command, and 4 s behind the tracker
FULL_POINTS = 100
HIT_PENALTY = FULL_POINTS * 9 / 16  # for a forecast collision or red-light crossing


@dataclass(frozen=True)
class Score:
    points: float
    tick_flags: np.ndarray

    @property
    def flags(self) -> int:
        return int(np.bitwise_or.reduce(self.tick_flags))


def surroundings(env: PlannerDrive, agent: int) -> tuple[int, int] | None:
    """(vehicles ahead, light state that governs this vehicle), or None when the engine cannot tell."""
    leads, light = ctypes.c_int(), ctypes.c_int()
    known = native_library().path_scorer_surroundings(env.world, agent, ctypes.byref(leads), ctypes.byref(light))
    return (leads.value, light.value) if known else None


def score_path(env: PlannerDrive, agent: int, poses: np.ndarray, stop_light: int = NO_LIGHT) -> Score | None:
    """Score one row per tick after the current pose, which is the first row. stop_light is a light to respect.

    None when the vehicle has no route to score against.
    """
    rows = np.ascontiguousarray(poses, np.float64)
    if rows.ndim != 2 or rows.shape[1] != PLAN_COLUMNS or len(rows) < 2:
        raise ValueError(f"Expected [ticks + 1, {PLAN_COLUMNS}] poses including the current one")
    ticks = len(rows) - 1
    flags, points = np.zeros(ticks, np.uint32), ctypes.c_double()
    known = native_library().path_scorer_score(
        *(env.world, agent, stop_light, address(rows), ticks, address(flags), ctypes.byref(points))
    )
    return Score(points.value, flags) if known else None


def is_clear_of_stop_lines(env: PlannerDrive, agent: int, poses: np.ndarray) -> bool:
    """True when the driven poses stay on the route and behind the stop lines the vehicle can still respect."""
    rows = np.ascontiguousarray(poses, np.float64)
    return bool(native_library().path_scorer_is_clear_of_stop_lines(env.world, agent, address(rows), len(rows) - 1))


def penalized_points(score: Score) -> float:
    return max(0.0, score.points - HIT_PENALTY * bool(score.flags & (COLLISION | RED_LIGHT)))
