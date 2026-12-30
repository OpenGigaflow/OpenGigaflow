"""Native forecasts of what the vehicle will really do behind a reference path."""

from dataclasses import dataclass

import numpy as np

from ..layout import PLAN_COLUMNS, PLAN_ROWS, PLAN_XY, TICK_S, PlanCol, StateCol
from . import binding
from .drive import PlannerDrive
from .library import address, native_library


CHECK_TICKS = 21  # every driven command is checked 2.1 s ahead
# reference rows kept past the checked ticks: the pursuit steering of the slowest vehicle aims this far ahead
PURSUIT_LOOKAHEAD_TICKS = round(
    binding.PDM_PURSUIT_MIN_LOOKAHEAD_METERS / binding.TRACKED_MIN_STEERING_SPEED_MPS / TICK_S
)
CHECK_REFERENCE_ROWS = CHECK_TICKS + 1 + PURSUIT_LOOKAHEAD_TICKS
PROJECTED_PLAN_COLUMNS = [PlanCol.X, PlanCol.Y, PlanCol.HEADING, PlanCol.SPEED, PlanCol.STEERING]
PROJECTED_STATE_COLUMNS = [StateCol[column.name] for column in PROJECTED_PLAN_COLUMNS]


@dataclass(frozen=True)
class ExecutionCheck:
    """Impact ticks are 1-based and 0 means clear; violation None means the command may be driven."""

    boundary_tick: int | None
    collision_tick: int | None
    violation: str | None
    poses: np.ndarray | None

    @property
    def known(self) -> bool:
        return self.boundary_tick is not None

    @property
    def progress_m(self) -> float:
        """Distance between the current and the last forecast position; 0 without a forecast."""
        return 0.0 if self.poses is None else float(np.hypot(*(self.poses[-1, PLAN_XY] - self.poses[0, PLAN_XY])))

    @property
    def first_impact_tick(self) -> int:
        return min((tick for tick in (self.boundary_tick, self.collision_tick) if tick), default=0)


def lateral_alternatives(candidate_idx: int) -> list[int]:
    """Indices of the lateral offsets the native planner also scored next to the chosen candidate."""
    chosen = candidate_idx // binding.PDM_SPEED_FRACTION_COUNT
    return [offset for offset in range(binding.PDM_LATERAL_OFFSET_COUNT) if offset != chosen]


def project_reference(
    env: PlannerDrive,
    agent: int,
    state: np.ndarray,
    reference: np.ndarray,
    *,
    first_action: np.ndarray | None = None,
    stop_brake_tick: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Roll the vehicle along a reference. Returns (poses, commands, native states), or None without a projection."""
    projected = np.array(reference, dtype=np.float64, order="C", copy=True)
    if projected.ndim != 2 or projected.shape[1] != PLAN_COLUMNS or not 2 <= len(projected) <= PLAN_ROWS:
        raise ValueError(f"Expected a [2..{PLAN_ROWS}, {PLAN_COLUMNS}] reference at {TICK_S} s")
    commands = np.empty((len(projected) - 1, 2), np.float32)
    states = np.empty((len(projected) - 1, len(StateCol)), np.float64)
    first = None if first_action is None else np.ascontiguousarray(first_action, np.float32)
    if first is not None and first.shape != (2,):
        raise ValueError("Expected one normalized jerk command")
    if not native_library().project_tracked_reference(
        *(env.world, agent, address(projected), len(projected), address(first)),
        *(stop_brake_tick or 0, address(commands), address(states)),
    ):
        return None
    projected[0, PROJECTED_PLAN_COLUMNS] = np.asarray(state)[PROJECTED_STATE_COLUMNS]
    projected[1:, PROJECTED_PLAN_COLUMNS] = states[:, PROJECTED_STATE_COLUMNS]
    # The poses keep the lane height of the reference; the physical height is StateCol.Z of the states.
    return projected, commands, states


def check_execution(
    env: PlannerDrive, agent: int, action: np.ndarray, reference: np.ndarray | None, stop_brake_tick: int | None
) -> ExecutionCheck:
    """Drive the command, then the reference, for CHECK_TICKS ticks and report the first boundary or vehicle hit."""
    first = np.ascontiguousarray(action, np.float32)
    path = None if reference is None else np.ascontiguousarray(reference[:CHECK_REFERENCE_ROWS], np.float64)
    impacts = np.empty(2, np.int32)
    poses = np.empty((CHECK_TICKS + 1, PLAN_COLUMNS), np.float64)
    status = native_library().check_tracked_command_execution(
        *(env.world, agent, address(path), 0 if path is None else len(path), CHECK_TICKS),
        *(address(first), stop_brake_tick or 0, address(impacts), address(poses)),
    )
    if status == binding.EXECUTION_INACTIVE:
        return ExecutionCheck(0, 0, "inactive", None)
    if status != binding.EXECUTION_CHECKED:
        return ExecutionCheck(None, None, "projection_unavailable", None)
    boundary, collision = map(int, impacts)
    violation = None
    if boundary and (not collision or boundary <= collision):
        violation = "projected_boundary"
    elif collision:
        violation = "projected_collision"
    return ExecutionCheck(boundary, collision, violation, poses)
