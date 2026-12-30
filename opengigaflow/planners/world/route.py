"""Distance along a lane route."""

import numpy as np

from ..layout import TICK_S
from .map_index import load_map


START_SEARCH_M = 40.0  # past the first lane; farther on, a route that crosses itself passes its start again
PROJECTION_SLACK_M = 2.0
MIN_SEGMENT_SQUARED_M2 = 1e-12


def route_polyline(lanes: list[int], map_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Lane centre points of the route, joined, and their arc length."""
    road_xy = load_map(map_path).road_xy
    points = np.vstack([road_xy[lane] for lane in lanes])
    steps = np.hypot(*np.diff(points, axis=0).T)
    return points, np.concatenate([[0.0], np.cumsum(steps)])


def start_distance(points: np.ndarray, arc: np.ndarray, first_lane_points: int, xy: np.ndarray) -> float:
    """Arc length of the route vertex nearest to xy, searched near the start of the route."""
    count = int(np.searchsorted(arc, arc[first_lane_points - 1] + START_SEARCH_M, "right"))
    distance = np.hypot(*(points[:count] - xy).T)
    return float(arc[int(np.argmin(distance))])


def advance_distance(points: np.ndarray, arc: np.ndarray, xy: np.ndarray, previous_m: float, speed_mps: float) -> float:
    """Nearest point of the route within reach of the previous distance, so a route that passes itself cannot jump."""
    low = previous_m - PROJECTION_SLACK_M
    high = previous_m + abs(speed_mps) * TICK_S + PROJECTION_SLACK_M
    first = max(0, int(np.searchsorted(arc, low, "right")) - 1)
    last = min(len(points) - 1, int(np.searchsorted(arc, high, "left")) + 1)
    if last <= first:
        return float(previous_m)
    start = points[first:last]
    step = points[first + 1 : last + 1] - points[first:last]
    share, length_m = project_on_segments(xy, start, step)
    i = int(np.argmin(np.hypot(*(start + share[:, None] * step - xy).T)))
    return float(min(max(arc[first + i] + share[i] * length_m[i], low), high))


def project_on_segments(xy: np.ndarray, start: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of each segment at which it is nearest to xy, and the segment lengths."""
    squared = np.maximum((step**2).sum(axis=1), MIN_SEGMENT_SQUARED_M2)
    return np.clip(((xy - start) * step).sum(axis=1) / squared, 0.0, 1.0), np.sqrt(squared)
