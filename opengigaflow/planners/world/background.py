"""Background vehicles: slow drivers and vehicles that break down in their lane. They only brake harder than planned."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..layout import XY, Kinematics
from ..native.drive import PlannerDrive
from ..tracking.jerk_dynamics import ACCEL_MAX_MPS2, JERK_BRAKE_MPS3, JERK_FORWARD_MPS3
from .map_index import FALLBACK_SPEED_LIMIT_MPS, Lane, load_map
from .randomness import DRIVERS, scene_rng


BACKGROUND_SHARE = 0.30  # default share of the placed vehicles
ROLES, ROLE_SHARES = ("blocker", "slow", "native"), (0.7, 0.15, 0.15)
STOP_LINE_CLEAR_M, LANE_END_CLEAR_M, LANE_START_CLEAR_M, MIN_BLOCK_LANE_M = 30.0, 20.0, 15.0, 55.0
FIRST_BLOCK_TICK, LAST_BLOCK_TICK = 10, 200
BREAKDOWN_DECEL_MPS2 = (1.5, 3.0)
SLOW_SPEED_SHARE = (0.3, 0.6)  # of the lane speed limit
SLOW_GAIN_PER_S, SLOW_DECEL_MPS2 = 0.8, 2.0
STANDING_MPS = 0.2
MAX_CURVE_ACCEL_MPS2 = 1.0
RESPONSE_S = 0.3


@dataclass
class Driver:
    role: str
    speed_share: float
    block_tick: int
    decel_mps2: float
    stopping: bool = False


class BackgroundDrivers:
    def __init__(self, slots: Iterable[int], seed: int) -> None:
        rng = scene_rng(seed, DRIVERS)
        self.drivers = {
            int(slot): Driver(
                role=str(rng.choice(ROLES, p=ROLE_SHARES)),
                speed_share=rng.uniform(*SLOW_SPEED_SHARE),
                block_tick=int(rng.integers(FIRST_BLOCK_TICK, LAST_BLOCK_TICK)),
                decel_mps2=float(rng.uniform(*BREAKDOWN_DECEL_MPS2)),
            )
            for slot in slots
        }
        self.tick = 0

    def limit(self, env: PlannerDrive, agents: list[int], actions: np.ndarray) -> None:
        """Lower the longitudinal command of slow and blocking vehicles in place."""
        lanes = load_map(env.map_files[0]).lanes
        self.tick += 1
        for slot, driver in self.drivers.items():
            if driver.role == "native" or not env.masks[slot]:
                continue
            if driver.role == "blocker" and self.tick < driver.block_tick:
                continue
            kin = env.get_agent_kinematics(int(agents[slot]))
            target = self._target_accel(driver, kin, lanes.get(int(kin["current_lane_idx"])))
            if target is None:
                continue
            jerk = (target - kin["accel_long_mps2"]) / RESPONSE_S
            command = jerk / (JERK_BRAKE_MPS3 if jerk < 0.0 else JERK_FORWARD_MPS3)
            actions[slot, 0] = min(actions[slot, 0], float(np.clip(command, -1.0, 1.0)))

    @staticmethod
    def _target_accel(driver: Driver, kin: Kinematics, lane: Lane | None) -> float | None:
        speed = kin["speed_signed_mps"]
        if driver.role == "slow":
            limit = lane.speed_limit_mps if lane else FALLBACK_SPEED_LIMIT_MPS
            return np.clip(SLOW_GAIN_PER_S * (driver.speed_share * limit - speed), -SLOW_DECEL_MPS2, ACCEL_MAX_MPS2)
        if not driver.stopping and not may_block(lane, kin, driver.decel_mps2):
            return None
        driver.stopping = True
        return -driver.decel_mps2 if speed > STANDING_MPS else 0.0


def may_block(lane: Lane | None, kin: Kinematics, decel_mps2: float) -> bool:
    """A vehicle may only break down on a straight part, away from lane ends, stop lines and junctions."""
    if lane is None or lane.has_light or lane.length_m < MIN_BLOCK_LANE_M:
        return False
    centre = np.asarray(kin["center_world_xyz"][XY])
    s_m = lane.arc_m[np.argmin(np.linalg.norm(lane.points[:, XY] - centre, axis=1))]
    rest_m = s_m + kin["speed_signed_mps"] ** 2 / (2.0 * decel_mps2)
    end_clear_m = STOP_LINE_CLEAR_M if lane.light_ahead else LANE_END_CLEAR_M
    too_close = s_m < LANE_START_CLEAR_M or lane.length_m - rest_m < end_clear_m
    return not too_close and abs(kin["accel_lat_mps2"]) <= MAX_CURVE_ACCEL_MPS2
