"""Gather all vehicles in one connected area at a chosen density, using only public engine setters."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..layout import BOX_SIZE, PLAN_HORIZON_S, TICK_S, XY, BoxCol, PoseCol, heading_vector
from ..native.drive import PlannerDrive
from ..native.queries import infraction_flags, is_driving
from ..tracking.jerk_dynamics import STEERING_LIMIT_RAD
from .clearance import HEIGHT_GATE_M, SIDE_MARGIN_M, SceneBoxes, contact_times, half_diagonal
from .map_index import Lane, MapIndex, load_map
from .randomness import PLACEMENT, scene_rng
from .route_path import RoutePath, braking_distance
from .settings import ENGINE_SETTINGS, SCENARIO_TICKS


@dataclass(frozen=True)
class Density:
    spacing_m: float  # mean distance between vehicle centres along a lane
    speed_share: tuple[float, float]  # start speed as a share of the lane speed limit


DENSITIES = {
    "flow": Density(45.0, (0.5, 1.0)),
    "dense": Density(22.0, (0.2, 0.8)),
    "jam": Density(11.0, (0.0, 0.25)),
}
MIN_GAP_M, LANE_END_CLEAR_M, MIN_LANE_M = 7.0, 6.0, 15.0
LIGHT_CLEAR_M = 4.0
MIN_MEAN_EXTRA_GAP_M = 0.5
PACE_JITTER = (0.85, 1.15)  # start speed of one vehicle as a share of its lane's pace
MAX_SIDE_OFFSET_M, MAX_HEADING_ERROR_DEG = 0.2, 1.0
STOP_DECEL_MPS2 = 3.0
MIN_ROUTE_M, MAX_START_ROUTE_LANES, ROUTE_ATTEMPTS = 200.0, 60, 6
PLACES_PER_VEHICLE = 2.2
PLACEMENT_ROUNDS = 4
ARRIVAL_SHARES = (0.5, 0.8, 0.3)  # points of the predecessor lane to try, as shares of its length
READBACK_TOLERANCE_M = 0.01
MAX_START_SPEED_MPS = ENGINE_SETTINGS["max_speed_mps"]  # the engine clips any faster start on the first tick
ROUTE_RESERVE_M = 100.0
ROUTE_M = MAX_START_SPEED_MPS * (SCENARIO_TICKS * TICK_S + PLAN_HORIZON_S) + ROUTE_RESERVE_M  # lasts a whole episode
START_LATERAL_ACCEL_MPS2 = 3.0  # below the engine's 4 m/s2 lateral limit
CURVE_LOOKAHEAD_S, MIN_CURVE_LOOKAHEAD_M = 2.0, 15.0
STOP_CHECK_TIMES_S = np.arange(0.0, MAX_START_SPEED_MPS / STOP_DECEL_MPS2 + TICK_S, TICK_S)


@dataclass(frozen=True)
class Place:
    slot: int
    lane_id: int
    route: list[int]


def random_route(start_lane: int, s_m: float, rng: np.random.Generator, lanes: dict[int, Lane]) -> list[int] | None:
    """Random exits until ROUTE_M metres, over new lanes where possible. None if the longest attempt is too short."""
    best, best_m = None, -1.0
    for _ in range(ROUTE_ATTEMPTS):
        path, total_m = [start_lane], lanes[start_lane].length_m - s_m
        while total_m < ROUTE_M and len(path) < MAX_START_ROUTE_LANES:
            exits = lanes[path[-1]].exits
            exits = [lane for lane in exits if lane not in path] or exits
            if not exits:
                break
            path.append(int(rng.choice(exits)))
            total_m += lanes[path[-1]].length_m
        if total_m > best_m:
            best, best_m = path, total_m
        if total_m >= ROUTE_M:
            break
    return best if best_m >= MIN_ROUTE_M else None


def places_on_lane(lane: Lane, density: Density, rng: np.random.Generator) -> Iterator[tuple[float, float]]:
    """(arc length, speed) of the vehicles on one lane, front first, each able to stop behind the next."""
    pace = rng.uniform(*density.speed_share) * lane.speed_limit_mps
    s_m = lane.length_m - LANE_END_CLEAR_M - rng.uniform(0.0, density.spacing_m)
    ahead = None
    for _ in range(int(lane.length_m / MIN_GAP_M) + 1):
        if s_m < LANE_END_CLEAR_M:
            return
        speed = min(pace * rng.uniform(*PACE_JITTER), MAX_START_SPEED_MPS)
        if ahead is not None:
            free_m = ahead[0] - s_m - MIN_GAP_M
            speed = min(speed, np.sqrt(max(0.0, ahead[1] ** 2 + 2 * STOP_DECEL_MPS2 * free_m)))
        if lane.light_ahead:
            free_m = lane.length_m - s_m - LIGHT_CLEAR_M
            speed = min(speed, np.sqrt(max(0.0, 2 * STOP_DECEL_MPS2 * free_m)))
        yield float(s_m), float(speed)
        ahead = (s_m, speed)
        s_m -= MIN_GAP_M + rng.exponential(max(MIN_MEAN_EXTRA_GAP_M, density.spacing_m - MIN_GAP_M))


def candidate_places(
    index: MapIndex, density: Density, needed: int, rng: np.random.Generator
) -> list[tuple[int, float, float]]:
    """Places on the lanes nearest to a random focal point; never inside a signalled junction."""
    focal = index.lane_middle_xy[rng.choice(len(index.lane_ids), p=index.lane_length_m / index.lane_length_m.sum())]
    places = []
    for lane_id in index.lane_ids[np.argsort(np.linalg.norm(index.lane_middle_xy - focal, axis=1))]:
        lane = index.lanes[int(lane_id)]
        if lane.has_light or lane.length_m < MIN_LANE_M or not lane.entries:
            continue
        places += [(int(lane_id), s_m, speed) for s_m, speed in places_on_lane(lane, density, rng)]
        if len(places) >= needed:
            break
    return places


def curve_speed_mps(path: RoutePath, speed_mps: float) -> float:
    """Highest start speed at which the curves of the next seconds stay within the start lateral acceleration."""
    curvature = path.max_curvature(max(MIN_CURVE_LOOKAHEAD_M, CURVE_LOOKAHEAD_S * speed_mps))
    return speed_mps if curvature <= 0.0 else min(speed_mps, float(np.sqrt(START_LATERAL_ACCEL_MPS2 / curvature)))


def straight_braking_poses(pose: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """[x, y, heading] at each check time while a vehicle brakes to a stop straight ahead."""
    speed_mps = float(np.linalg.norm(velocity))
    distance_m = braking_distance(speed_mps, STOP_DECEL_MPS2, STOP_CHECK_TIMES_S)
    heading = float(pose[BoxCol.HEADING])
    points = pose[XY] + distance_m[:, None] * heading_vector(heading)
    return np.column_stack([points, np.full_like(distance_m, heading)])


def lane_pose(lane: Lane, s_m: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Point and heading on the lane with a small random side offset and heading error."""
    i, share = lane.locate(s_m)
    point = lane.points[i] * (1 - share) + lane.points[i + 1] * share
    tangent = lane.points[i + 1, XY] - lane.points[i, XY]
    heading = float(np.arctan2(tangent[1], tangent[0]))
    side_m = rng.uniform(-MAX_SIDE_OFFSET_M, MAX_SIDE_OFFSET_M)
    point = point + side_m * np.array([-np.sin(heading), np.cos(heading), 0.0])
    return point, heading + float(np.deg2rad(rng.uniform(-MAX_HEADING_ERROR_DEG, MAX_HEADING_ERROR_DEG)))


class PlacementError(ValueError):
    """The scene cannot hold the requested vehicles at the requested density."""


class Gathering:
    """Places the fleet in rounds. A vehicle whose native read-back disagrees gets another place in the next round."""

    def __init__(self, env: PlannerDrive, agents: list[int], density: str, seed: int) -> None:
        self.env, self.agents, self.density = env, agents, DENSITIES[density]
        self.index = load_map(env.map_files[0])
        self.rng = scene_rng(seed, PLACEMENT)
        self.counts = Counter()
        self.kinematics = [env.get_agent_kinematics(int(agent)) for agent in agents]
        self.boxes = SceneBoxes.from_env(env, self.kinematics)
        self.spawn_poses = self.boxes.poses[: len(agents)].copy()
        self.stop_tracks, self.start_curvature = {}, np.zeros(len(agents))
        self.boxes.poses[: len(agents), BoxCol.LENGTH] = 0.0  # vehicles still to be moved do not block a place

    def run(self) -> set[int]:
        """Returns the slots that could not be placed. They keep their spawn and follow the native plan, unjudged."""
        needed = int(PLACES_PER_VEHICLE * len(self.agents))
        places = iter(candidate_places(self.index, self.density, needed, self.rng))
        waiting = list(range(len(self.agents)))
        for _ in range(PLACEMENT_ROUNDS):
            placed = [place for place in (self._claim(slot, places) for slot in waiting) if place is not None]
            if not placed:
                break
            claimed = {place.slot for place in placed}
            waiting = self._install(placed) + [slot for slot in waiting if slot not in claimed]
            if not waiting:
                break
        never_placed = {slot for slot in range(len(self.agents)) if not self.boxes.poses[slot, BoxCol.LENGTH] > 0.0}
        self._stop_short_of_spawns(sorted(never_placed))
        self._check_clear_of_spawns(sorted(never_placed))
        dropped = never_placed | set(waiting)
        self.counts["dropped"] = len(dropped)
        self.env.recompute_observations()
        return dropped

    def _stop_short_of_spawns(self, never_placed: list[int]) -> None:
        """A placed vehicle that cannot brake to a stop before a vehicle left at its spawn starts at rest instead."""
        if not never_placed:
            return
        for slot in never_placed:
            self.boxes.poses[slot] = self.spawn_poses[slot]
            self.stop_tracks[slot] = straight_braking_poses(self.spawn_poses[slot], self.boxes.velocities[slot])
        moving = [slot for slot in sorted(self.stop_tracks) if slot not in never_placed]
        stopped = []
        for _ in range(len(moving) + 1):  # every round but the last stops at least one vehicle
            conflicts = [
                slot
                for slot in moving
                if not self._can_stop_apart(slot, self.stop_tracks[slot], self.boxes.poses[slot])
            ]
            if not conflicts:
                break
            for slot in conflicts:
                self.boxes.velocities[slot] = 0.0
                self.stop_tracks[slot] = np.repeat(self.stop_tracks[slot][:1], len(STOP_CHECK_TIMES_S), axis=0)
            moving = [slot for slot in moving if slot not in conflicts]
            stopped += conflicts
        self.counts["stopped_for_unplaced"] = len(stopped)
        if stopped:
            stopped.sort()
            self._write_states(
                stopped,
                self.boxes.poses[stopped, : BoxCol.LENGTH],
                self.boxes.velocities[stopped],
                self.start_curvature[stopped],
            )

    def _check_clear_of_spawns(self, never_placed: list[int]) -> None:
        """Raise PlacementError when a placed vehicle touches an unplaced one now or within the first tick."""
        if not never_placed:
            return
        # only the vehicles moved here; the engine already kept its spawns apart from each other and from objects
        placed = sorted(set(range(len(self.agents))) - set(never_placed))
        touching = []
        for slot in never_placed:
            pose, velocity = self.spawn_poses[slot], self.boxes.velocities[slot]
            probe = SceneBoxes(
                np.vstack([self.boxes.poses[placed], pose]), np.vstack([self.boxes.velocities[placed], velocity])
            )
            # true box sizes: the margin keeps new places apart, but two real boxes can sit closer
            if not probe.is_clear(pose, velocity, len(placed), margin_m=0.0):
                touching.append(slot)
        if touching:
            raise PlacementError(
                f"{len(never_placed)} of {len(self.agents)} vehicles found no place at this density and placed "
                f"vehicles touch {len(touching)} of them: use fewer vehicles or another --density"
            )

    def _claim(self, slot: int, places: Iterator[tuple[int, float, float]]) -> Place | None:
        for lane_id, s_m, speed in places:
            self.counts["tried"] += 1
            route = random_route(lane_id, s_m, self.rng, self.index.lanes)
            if route is None:
                self.counts["reject:short_route"] += 1
                continue
            path = RoutePath(self.index.lanes, route, s_m)
            speed = curve_speed_mps(path, speed)
            point, heading = lane_pose(self.index.lanes[lane_id], s_m, self.rng)
            kin = self.kinematics[slot]
            pose = np.array([*point, heading, kin["length_m"], kin["width_m"]])
            velocity = speed * heading_vector(heading)[0]
            if not self.boxes.is_clear(pose, velocity, slot):
                self.counts["reject:overlap"] += 1
                continue
            track = path.braking_poses(speed, STOP_DECEL_MPS2, STOP_CHECK_TIMES_S)
            if not self._can_stop_apart(slot, track, pose):
                self.counts["reject:cannot_stop"] += 1
                continue
            self.boxes.poses[slot], self.boxes.velocities[slot] = pose, velocity
            self.stop_tracks[slot], self.start_curvature[slot] = track, float(path.curvature(0.0))
            return Place(slot, lane_id, route)
        return None

    def _can_stop_apart(self, slot: int, track: np.ndarray, pose: np.ndarray) -> bool:
        """True if this vehicle and every placed one can brake to a stop along their routes without touching."""
        others = np.array([other for other in self.stop_tracks if other != slot], int)
        if not len(others):
            return True
        tracks = np.stack([self.stop_tracks[other] for other in others])
        other_poses = self.boxes.poses[others]
        travel_m = np.linalg.norm(tracks[:, -1, XY] - tracks[:, 0, XY], axis=1)
        reach_m = travel_m + np.linalg.norm(track[-1, XY] - track[0, XY])
        reach_m += half_diagonal(pose) + half_diagonal(other_poses) + SIDE_MARGIN_M
        near = (np.linalg.norm(other_poses[:, XY] - track[0, XY], axis=1) < reach_m) & (
            np.abs(other_poses[:, BoxCol.Z] - pose[BoxCol.Z]) < HEIGHT_GATE_M
        )
        if not near.any():
            return True
        tracks, sizes = tracks[near], other_poses[near, BOX_SIZE] + 2 * SIDE_MARGIN_M
        own_size, still = pose[BOX_SIZE] + 2 * SIDE_MARGIN_M, np.zeros((len(sizes), 2))
        level = np.zeros(len(sizes))
        for tick, own in enumerate(track):
            boxes = np.column_stack([tracks[:, tick, XY], level, tracks[:, tick, PoseCol.HEADING], sizes])
            own_box = np.r_[own[XY], 0.0, own[PoseCol.HEADING], own_size]
            if np.any(contact_times(own_box, np.zeros(2), boxes, still) <= 0.0):
                return False
        return True

    def _install(self, placed: list[Place]) -> list[int]:
        lanes = self.index.lanes
        came_from = {place.slot: int(self.rng.choice(lanes[place.lane_id].entries)) for place in placed}
        self.counts["no_arrival"] += len(placed) - self._pass_over(came_from)
        slots = [place.slot for place in placed]
        curvature = self.start_curvature[slots]
        self._write_states(slots, self.boxes.poses[slots, : BoxCol.LENGTH], self.boxes.velocities[slots], curvature)
        for place in placed:
            self.env.set_agent_route(int(self.agents[place.slot]), place.route)
        # The second write refreshes the current lane now that the new route is installed.
        self._write_states(slots, self.boxes.poses[slots, : BoxCol.LENGTH], self.boxes.velocities[slots], curvature)
        rejected = [place.slot for place in placed if not self._reads_back(place, came_from[place.slot])]
        self.counts["placed"] += len(placed) - len(rejected)
        self.counts["reject:native_readback"] += len(rejected)
        return rejected

    def _write_states(
        self, slots: list[int], poses: np.ndarray, velocities: np.ndarray, curvature: np.ndarray | None = None
    ) -> None:
        """Write poses and velocities; the steering and yaw rate follow the lane curvature at each pose."""
        curvature = np.zeros(len(slots)) if curvature is None else np.asarray(curvature, float)
        wheelbase_m = np.array([self.kinematics[slot]["wheelbase_m"] for slot in slots])
        steering = np.clip(np.arctan(wheelbase_m * curvature), -STEERING_LIMIT_RAD, STEERING_LIMIT_RAD)
        yaw_rate = np.linalg.norm(velocities, axis=1) * curvature
        ids = [self.agents[slot] for slot in slots]
        self.env.set_agent_states(ids, *poses.T, *velocities.T, yaw_rate, np.zeros(len(slots)), steering=steering)

    def _pass_over(self, came_from: dict[int, int]) -> int:
        """Move every vehicle over a predecessor of its new lane, which sets its lights; count those seen there."""
        left = dict(came_from)
        for share in ARRIVAL_SHARES:
            if not left:
                break
            slots = list(left)
            poses = []
            for slot in slots:
                lane = self.index.lanes[left[slot]]
                i, fraction = lane.locate(share * lane.length_m)
                step = lane.points[i + 1] - lane.points[i]
                poses.append([*(lane.points[i] + fraction * step), np.arctan2(step[1], step[0])])
            self._write_states(slots, np.array(poses, float), np.zeros((len(slots), 2)))
            for slot in slots:
                kin = self.env.get_agent_kinematics(int(self.agents[slot]))
                if kin["current_lane_idx"] == left[slot]:
                    del left[slot]
        return len(came_from) - len(left)

    def _reads_back(self, place: Place, came_from_lane: int) -> bool:
        agent = int(self.agents[place.slot])
        kin = self.env.get_agent_kinematics(agent)
        goal = self.env.get_agent_goal_state(agent)
        cursor = max(0, goal["current_route_idx"])
        route = goal["route_lanes"]
        expected_xy = self.boxes.poses[place.slot, XY]
        return bool(
            kin["previous_lane_idx"] == came_from_lane
            and kin["red_light_latched_idx"] < 0
            and is_driving(kin)
            and kin["current_lane_idx"] == place.lane_id
            and not any(infraction_flags(kin))
            and goal["goal_count"]
            and cursor < len(route)
            and route[cursor] == place.lane_id
            and np.allclose(kin["center_world_xyz"][XY], expected_xy, rtol=0.0, atol=READBACK_TOLERANCE_M)
        )
