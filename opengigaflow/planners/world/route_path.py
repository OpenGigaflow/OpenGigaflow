"""One lane route as a single centreline: points, heading and curvature by distance, and a braking track along it."""

import numpy as np

from ..layout import XY
from .map_index import Lane


DUPLICATE_POINT_M = 1e-3
CURVATURE_HALF_WINDOW_M = 2.5
CURVE_SAMPLE_STEP_M = 1.0


class RoutePath:
    """Centreline of a route; distances are measured from arc length start_m on its first lane."""

    def __init__(self, lanes: dict[int, Lane], route: list[int], start_m: float) -> None:
        xy = np.vstack([lanes[lane_id].points[:, XY] for lane_id in route])
        xy = xy[
            np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > DUPLICATE_POINT_M]
        ]  # lanes share their end points
        step = np.diff(xy, axis=0)
        self.xy = xy
        self.arc_m = np.r_[0.0, np.linalg.norm(step, axis=1).cumsum()] - start_m
        self.segment_heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))

    def point(self, distance_m: float | np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(distance_m, self.arc_m, column) for column in self.xy.T])

    def heading(self, distance_m: float | np.ndarray) -> np.ndarray:
        segment = np.searchsorted(self.arc_m, distance_m, side="right") - 1
        return self.segment_heading[np.clip(segment, 0, len(self.segment_heading) - 1)]

    def curvature(self, distance_m: float | np.ndarray) -> np.ndarray:
        """Signed curvature in 1/m, left turns positive, from the heading change over a few metres."""
        distance_m = np.asarray(distance_m, float)
        turn = self.heading(distance_m + CURVATURE_HALF_WINDOW_M) - self.heading(distance_m - CURVATURE_HALF_WINDOW_M)
        return turn / (2 * CURVATURE_HALF_WINDOW_M)

    def max_curvature(self, ahead_m: float) -> float:
        return float(np.abs(self.curvature(np.arange(0.0, ahead_m + CURVE_SAMPLE_STEP_M, CURVE_SAMPLE_STEP_M))).max())

    def braking_poses(self, speed_mps: float, decel_mps2: float, times_s: np.ndarray) -> np.ndarray:
        """[x, y, heading] at each time while braking from speed_mps to a stop along the centreline."""
        distance_m = braking_distance(speed_mps, decel_mps2, times_s)
        return np.column_stack([self.point(distance_m), self.heading(distance_m)])


def braking_distance(speed_mps: float, decel_mps2: float, times_s: np.ndarray) -> np.ndarray:
    """Metres travelled at each time while braking from speed_mps to a stop."""
    moving_s = np.minimum(times_s, speed_mps / decel_mps2)
    return speed_mps * moving_s - 0.5 * decel_mps2 * moving_s**2
