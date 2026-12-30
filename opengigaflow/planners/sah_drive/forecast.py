"""Judge one path the way the vehicle would really drive it from its current state."""

from dataclasses import dataclass

import numpy as np

from ..layout import PLAN_COLUMNS, TICK_S, PlanCol, StateCol
from ..native.execution import PURSUIT_LOOKAHEAD_TICKS, check_execution, project_reference
from ..native.stop_line import enforce_stop
from ..pdm_hybrid.selector import CommandSelector
from ..tracking.tracker import Tracking
from .scorer import (
    FAR_TICKS,
    NEAR_TICKS,
    OFF_ROAD,
    OFF_ROUTE,
    REVERSE,
    Score,
    is_clear_of_stop_lines,
    penalized_points,
    score_path,
)


SHAPE_VIOLATIONS = OFF_ROAD | OFF_ROUTE | REVERSE
START_COLUMNS = [PlanCol.X, PlanCol.Y, PlanCol.Z, PlanCol.HEADING]


@dataclass(frozen=True)
class NearResult:
    """What happens within 2.1 s when the vehicle starts to follow a path now."""

    clear: bool
    tracking: Tracking


class PathForecaster:
    """Forecasts for one vehicle at one tick."""

    def __init__(self, selector: CommandSelector) -> None:
        self.selector = selector
        self.env, self.agent, self.kinematics = selector.env, selector.agent, selector.plan

    def shape_violations(self, path: np.ndarray) -> int:
        """Flags of a path that itself leaves the road or the route or reverses within 4 s; 0 when it does not."""
        rows = _clocked(path, FAR_TICKS)
        kin = self.kinematics
        rows[0, START_COLUMNS] = (*kin["native_local_xy"], kin["z_m"], kin["heading_rad"])
        score = self._score(rows)
        return score.flags if score is not None and score.flags & SHAPE_VIOLATIONS else 0

    def near(self, path: np.ndarray) -> NearResult | None:
        """None when the path cannot be driven or judged, or when the stop-line rule would change the command."""
        plan = self.selector.plan
        tracking = self.selector.track(path, None)
        action = np.ascontiguousarray(np.clip(tracking.action, -1.0, 1.0), np.float32)
        tracking = Tracking(action, tracking.reference, tracking.stop_brake_tick)
        _, stop_reason = enforce_stop(self.env, self.agent, plan, action, tracking, self.selector.native)
        if stop_reason is not None:
            return None
        check = check_execution(self.env, self.agent, action, tracking.reference, tracking.stop_brake_tick)
        if check.poses is None:
            return None
        driven = self._score(check.poses)
        if driven is None:
            return None
        planned_rows = _clocked(path, NEAR_TICKS)
        planned_rows[0, START_COLUMNS] = check.poses[0, START_COLUMNS]
        planned = self._score(planned_rows)
        if planned is None:
            return None
        clear = check.violation is None and not driven.flags and not planned.flags
        return NearResult(clear and self._clear_of_stop_lines(check.poses), tracking)

    def far(self, tracking: Tracking) -> Score | None:
        """Score of 4 s of vehicle motion behind the tracker, or None when it cannot be judged."""
        rows = project_reference(
            *(self.env, self.agent, self.selector.state),
            tracking.reference[: FAR_TICKS + 1 + PURSUIT_LOOKAHEAD_TICKS],
            first_action=tracking.action,
            stop_brake_tick=tracking.stop_brake_tick,
        )
        if rows is None:
            return None
        poses, _, states = rows
        poses = _clocked(poses, FAR_TICKS)
        poses[0, PlanCol.Z] = self.kinematics["z_m"]
        poses[1:, PlanCol.Z] = states[:FAR_TICKS, StateCol.Z]
        return self._score(poses)

    def points(self, tracking: Tracking) -> tuple[float | None, Score | None]:
        """(points, score) over 4 s. Points are 0 when the vehicle would leave its route lanes."""
        score = self.far(tracking)
        if score is None:
            return None, None
        return 0.0 if score.flags & OFF_ROUTE else penalized_points(score), score

    def _score(self, poses: np.ndarray) -> Score | None:
        return score_path(self.env, self.agent, poses, self.kinematics["stop_light_idx"])

    def _clear_of_stop_lines(self, poses: np.ndarray) -> bool:
        on_lane = self.kinematics["current_lane_idx"] >= 0
        return on_lane and is_clear_of_stop_lines(self.env, self.agent, poses)


def _clocked(path: np.ndarray, ticks: int) -> np.ndarray:
    rows = path[: ticks + 1, :PLAN_COLUMNS].copy()
    rows[:, PlanCol.TIME] = np.arange(ticks + 1) * TICK_S
    return rows
