"""Clock, array columns and value types shared by the planner modules."""

from enum import IntEnum
from typing import Any, TypeAlias

import numpy as np

from .native import binding


Kinematics: TypeAlias = dict[str, Any]  # PlannerDrive.get_agent_kinematics
NativePlan: TypeAlias = dict[str, Any]  # PlannerDrive.get_pdm_plan: the plan and the kinematics it starts from

TICK_S = 0.1  # the engine step for which both planners, the tracker and the path scorers are built
CLOCK_TOLERANCE_S = 1e-6
PLAN_HORIZON_S = binding.PDM_QUERY_MAX_HORIZON_S
PLAN_ROWS = binding.PDM_MAX_ROLLOUT_STEPS  # the current state and one row per tick of the horizon
LEARNED_POSES, LEARNED_POSE_INTERVAL_S = 16, 0.5  # output of both released networks: 8 s


class PlanCol(IntEnum):
    """Columns of a plan row, in the engine's order."""

    TIME = 0
    X = 1
    Y = 2
    Z = 3
    HEADING = 4
    SPEED = 5
    STEERING = 6


class StateCol(IntEnum):
    """Columns of a vehicle state. Forecast states of the engine carry the height Z as well."""

    X = 0
    Y = 1
    HEADING = 2
    SPEED = 3
    ACCEL_LONG = 4
    ACCEL_LAT = 5
    STEERING = 6
    Z = 7


class PoseCol(IntEnum):
    X = 0
    Y = 1
    HEADING = 2


class BoxCol(IntEnum):
    """Columns of a placed vehicle box."""

    X = 0
    Y = 1
    Z = 2
    HEADING = 3
    LENGTH = 4
    WIDTH = 5


XY = slice(0, 2)  # of states, poses, boxes and points
PLAN_COLUMNS = len(PlanCol)
PLAN_XY = slice(PlanCol.X, PlanCol.Y + 1)
PLAN_POSE = [PlanCol.X, PlanCol.Y, PlanCol.HEADING]
STATE_COLUMNS = StateCol.Z  # a state without its height
BOX_SIZE = slice(BoxCol.LENGTH, BoxCol.WIDTH + 1)


def wrap_heading(angle: np.ndarray) -> np.ndarray:
    """Angle in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def heading_vector(heading: float | np.ndarray) -> np.ndarray:
    """Unit vectors that point along the headings, one row each."""
    return np.column_stack([np.cos(heading), np.sin(heading)])
