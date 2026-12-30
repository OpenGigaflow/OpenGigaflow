"""Lookup tables of one map file, read once per process."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from data_utils.mirror_map_bin import read_bin

from ..layout import XY
from ..native import binding
from .red_light import approach_lights, lane_lights


DRIVABLE_LANE_TYPES = (binding.LANE_FREEWAY, binding.LANE_SURFACE_STREET)
FALLBACK_SPEED_LIMIT_MPS = 13.9  # 50 km/h
MIN_SPEED_LIMIT_MPS, MAX_SPEED_LIMIT_MPS = 1.0, 40.0  # a limit outside this range is a map error
MIN_SEGMENT_M = 1e-6


@dataclass
class Lane:
    points: np.ndarray
    step_m: np.ndarray
    arc_m: np.ndarray
    length_m: float
    exits: list[int]
    entries: list[int]
    speed_limit_mps: float
    has_light: bool
    light_ahead: bool = False

    def locate(self, s_m: float) -> tuple[int, float]:
        """Index of the segment that holds an arc length, and the share of the segment before it."""
        i = min(len(self.step_m) - 1, int(np.searchsorted(self.arc_m, s_m, side="right") - 1))
        share = (s_m - self.arc_m[i]) / max(self.step_m[i], MIN_SEGMENT_M)
        return i, share


@dataclass(frozen=True)
class MapIndex:
    road_xy: list[np.ndarray]
    lane_lights: dict[int, list[int]]
    approach_lights: dict[int, list[int]]
    lanes: dict[int, Lane]
    lane_ids: np.ndarray
    lane_middle_xy: np.ndarray
    lane_length_m: np.ndarray


@lru_cache(maxsize=1)
def load_map(map_path: str) -> MapIndex:
    data = read_bin(Path(map_path))
    lights = lane_lights(data["traffic"])
    lanes = _drivable_lanes(data["roads"], lights)
    ids = np.array(sorted(lanes))
    return MapIndex(
        road_xy=[np.column_stack([road["x"], road["y"]]).astype(np.float64) for road in data["roads"]],
        lane_lights=lights,
        approach_lights=approach_lights(data["traffic"], data["roads"]),
        lanes=lanes,
        lane_ids=ids,
        lane_middle_xy=np.array([lanes[i].points[len(lanes[i].points) // 2, XY] for i in ids]),
        lane_length_m=np.array([lanes[i].length_m for i in ids]),
    )


def _drivable_lanes(roads: list[dict], lights: dict[int, list[int]]) -> dict[int, Lane]:
    lanes = {}
    for road in roads:
        if road["type"] not in DRIVABLE_LANE_TYPES or road["S"] < 2:
            continue
        points = np.column_stack([road["x"], road["y"], road["z"]]).astype(float)
        step = np.linalg.norm(np.diff(points[:, XY], axis=0), axis=1)
        limit = float(road["speed_limit"])
        lanes[int(road["id"])] = Lane(
            points=points,
            step_m=step,
            arc_m=np.r_[0.0, step.cumsum()],
            length_m=float(step.sum()),
            exits=[int(lane) for lane in road["exit_lanes"] if lane >= 0],
            entries=[int(lane) for lane in road["entry_lanes"] if lane >= 0],
            speed_limit_mps=limit if MIN_SPEED_LIMIT_MPS < limit < MAX_SPEED_LIMIT_MPS else FALLBACK_SPEED_LIMIT_MPS,
            has_light=int(road["id"]) in lights,
        )
    for lane in lanes.values():
        lane.exits = [other for other in lane.exits if other in lanes]
        lane.entries = [other for other in lane.entries if other in lanes]
        lane.light_ahead = any(lanes[other].has_light for other in lane.exits)
    return lanes
