"""Judge one vehicle's drive to its current goal."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..layout import XY, Kinematics, StateCol
from ..native import binding
from ..native.queries import INFRACTION_NAMES, infraction_flags, is_driving
from .map_index import load_map
from .red_light import NOT_RED_LABELS, classify_red_flag
from .route import advance_distance, project_on_segments, route_polyline, start_distance


MAX_ROUTE_LANES = binding.MAX_ROUTE_LENGTH
GOAL_ALONG_M, GOAL_RADIUS_M = 5.0, 10.0
OFF_ROUTE_TICKS = 20
NEAR_ROUTE_M = 1.75  # half a lane: where lanes merge, the engine may name the other lane of a vehicle on its route
ON_LANE_M, TIE_M, BEHIND_M = 0.02, 1e-3, 1e-3
GOAL = "GOAL"


@dataclass(frozen=True)
class Task:
    route_lanes: list[int]
    goal_xy: np.ndarray
    goal_route_m: float


class SlotJudge:
    """Follows one vehicle tick by tick. The first event ends its task."""

    def __init__(self, map_path: str, task: Task, kinematics: Kinematics) -> None:
        if len(task.route_lanes) > MAX_ROUTE_LANES:
            raise ValueError("The installed route is longer than the judged window")
        self.task = task
        self.index = load_map(map_path)
        self.points, self.arc = route_polyline(task.route_lanes, map_path)
        self.start_m = self.distance_m = start_distance(
            *(self.points, self.arc, len(self.index.road_xy[task.route_lanes[0]]), position_xy(kinematics))
        )
        self.last_lane = int(kinematics["current_lane_idx"])
        self.red_flagged = self.red_dismissed = False
        self.off_route_ticks = 0

    def step(self, kinematics: Kinematics) -> str | None:
        """Outcome of this tick, or None while the vehicle is still on its way."""
        xy = position_xy(kinematics)
        speed = kinematics["state"][StateCol.SPEED]
        self.distance_m = advance_distance(self.points, self.arc, xy, self.distance_m, speed)
        lane = int(kinematics["current_lane_idx"])
        collision, offroad, red, stop_sign = infraction_flags(kinematics)
        self._update_red_flag(red, collision or offroad, kinematics["traffic_control_states"], lane)
        flags = (collision, offroad, red and not self.red_dismissed, stop_sign)
        near_goal = np.linalg.norm(xy - self.task.goal_xy) <= GOAL_RADIUS_M
        if self.distance_m - self.start_m >= self.task.goal_route_m - GOAL_ALONG_M and near_goal:
            return GOAL
        if any(flags):
            return INFRACTION_NAMES[flags.index(True)]
        if kinematics["autoreset_pending"]:
            return None  # the engine episode ended on this tick; the vehicle was not removed
        if not is_driving(kinematics):
            return "REMOVED"
        on_route = lane in self.task.route_lanes or self._distance_to_route(xy) <= NEAR_ROUTE_M
        self.off_route_ticks = 0 if on_route else self.off_route_ticks + 1
        return "OFF_ROUTE" if self.off_route_ticks >= OFF_ROUTE_TICKS else None

    def _distance_to_route(self, xy: np.ndarray) -> float:
        nearest = [np.interp(self.distance_m, self.arc, column) for column in self.points.T]
        return float(np.linalg.norm(xy - nearest))

    def _update_red_flag(self, red: bool, other_infraction: bool, light_states: Sequence[int], lane: int) -> None:
        """A new red flag is dismissed for as long as it lasts when the vehicle's own light was not red."""
        if red and not self.red_flagged and not other_infraction:
            lanes = sorted({lane, self.last_lane} - {-1})
            label = classify_red_flag(self.index.lane_lights, self.index.approach_lights, light_states, lanes)
            self.red_dismissed = label in NOT_RED_LABELS
        if not red:
            self.red_dismissed = False
        self.red_flagged, self.last_lane = red, lane


def position_xy(kinematics: Kinematics) -> np.ndarray:
    return np.asarray(kinematics["state"][XY], float)


def native_task(
    map_path: str, goal_state: dict[str, Any], kinematics: Kinematics, *, from_current_lane: bool = False
) -> Task | None:
    """Drive to the last goal the engine holds for this vehicle. None if that goal is not on its route."""
    cursor = max(0, goal_state["current_route_idx"])
    lanes = list(goal_state["route_lanes"])
    if not lanes or not goal_state["goal_count"] or goal_state["current_route_idx"] >= len(lanes):
        return None
    if from_current_lane:
        lanes, cursor = lanes[cursor:], 0
    goal = np.asarray(goal_state["goals_world_xyz"][-1][XY], float)
    points, arc = route_polyline(lanes, map_path)
    first_lane_points = len(load_map(map_path).road_xy[lanes[0]])
    start_m = start_distance(points, arc, first_lane_points, position_xy(kinematics))
    options = [
        option
        for option in _goal_positions(map_path, lanes, goal_state["goal_lanes"][-1], cursor, goal, arc)
        if option[1] >= start_m - BEHIND_M
    ]
    if not options:
        return None
    # A route that visits the goal lane twice ends at the first visit.
    nearest = min(distance for distance, _ in options)
    finish_m = min(position for distance, position in options if distance <= nearest + TIE_M)
    return Task(lanes, goal, finish_m - start_m)


def _goal_positions(
    map_path: str, lanes: list[int], goal_lane: int, cursor: int, goal: np.ndarray, arc: np.ndarray
) -> Iterator[tuple[float, float]]:
    """(distance to the lane, arc length) of the goal on every visit of its lane from the cursor on."""
    road_xy = load_map(map_path).road_xy
    offset = 0
    for visit, lane in enumerate(lanes):
        points = road_xy[lane]
        if lane == goal_lane and visit >= cursor and len(points) > 1:
            step = np.diff(points, axis=0)
            share, length_m = project_on_segments(goal, points[:-1], step)
            distance = np.linalg.norm(points[:-1] + share[:, None] * step - goal, axis=1)
            for j in np.flatnonzero(distance < ON_LANE_M):
                yield float(distance[j]), float(arc[offset + j] + share[j] * length_m[j])
        offset += len(points)
