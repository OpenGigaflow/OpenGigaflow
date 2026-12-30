"""Engine queries that the planners add: plan horizon, installed routes, shared layouts and the jerk model copy."""

import numpy as np
import pytest

from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.planners.layout import PlanCol, StateCol
from opengigaflow.planners.native import binding
from opengigaflow.planners.native.drive import PlannerDrive
from opengigaflow.planners.native.execution import ExecutionCheck, check_execution, project_reference
from opengigaflow.planners.native.library import native_library
from opengigaflow.planners.native.queries import actuation_limits, is_driving, physical_state, standstill_deadband
from opengigaflow.planners.native.stop_line import query_plan
from opengigaflow.planners.pdm_hybrid.features import CENTERLINE_POINTS
from opengigaflow.planners.sah_drive.scorer import (
    FAR_TICKS,
    NO_LIGHT,
    RED_LIGHT,
    is_clear_of_stop_lines,
    score_path,
)
from opengigaflow.planners.tracking.jerk_dynamics import step_jerk
from opengigaflow.planners.world.map_index import load_map
from opengigaflow.planners.world.red_light import RED, YELLOW
from opengigaflow.planners.world.settings import scene_settings
from planner_helpers import TOWN03, TOWN03_STRAIGHT_LANE, TOWN04, TOWN05


AGENTS = 8
ENGINE_ACCELERATION_MPS2 = 2.5
TOWN03_HEIGHT_STEP_LANE = 105  # the map height jumps by 3.2 m within one metre
FORK_LANE_M, FORKS = 12.0, 40
ROUTE_LANES = 10  # long enough for an 8 s plan behind the light
TOWN05_LIGHTS = [(17, 514, 39), (289, 438, 20)]  # (lane, next lane, light) whose painted line ends beside the lane
TOWN04_EARLY_LINE = (463, 53)  # (lane, next lane): the stop line lies well before the lane that its light controls
SMALL_SCENE = {
    "num_agents": 4,
    "min_agents_per_env": 4,
    "max_agents_per_env": 4,
    "num_maps": 1,
    "scenario_length": 100,
    "goal_source": "route",
}


@pytest.fixture(scope="module")
def env():
    drive = PlannerDrive(**scene_settings(TOWN03, AGENTS, seed=0))
    drive.reset(seed=0)
    yield drive
    drive.close()


def first_agent(env):
    return int(env.get_state()[0]["active_agent_indices"][0])


def test_python_columns_match_the_engine():
    assert len(PlanCol) == binding.PLAN_COLUMN_COUNT
    assert len(StateCol) == binding.TRACKED_STATE_COUNT
    assert CENTERLINE_POINTS == binding.PDM_QUERY_CENTERLINE_POINTS


@pytest.mark.parametrize("horizon_s", [0.1, np.float32(0.1), 0.2, 2.0, 8.0])
def test_plan_ends_at_every_horizon_from_one_tick_on(env, horizon_s):
    plan = env.get_pdm_plan(first_agent(env), horizon_s=horizon_s)
    assert plan["valid"], plan["invalid_reason"]
    assert len(plan["trajectory"]) == round(float(horizon_s) / env.dt) + 1
    assert plan["trajectory"][-1][PlanCol.TIME] == pytest.approx(float(horizon_s), abs=1e-5)


def test_a_shorter_plan_is_the_start_of_the_longest_one(env):
    agent = first_agent(env)
    longest, short = (env.get_pdm_plan(agent, horizon_s=horizon_s)["trajectory"] for horizon_s in (8.0, 1.0))
    np.testing.assert_allclose(short, longest[: len(short)], atol=1e-5)


@pytest.mark.parametrize("horizon_s", [0.0, 0.099, 8.1, -1.0, float("nan"), float("inf")])
def test_plan_refuses_a_horizon_outside_its_range(env, horizon_s):
    agent = first_agent(env)
    with pytest.raises(ValueError):
        env.get_pdm_plan(agent, horizon_s=horizon_s)


def test_a_connected_route_is_installed(env):
    agent, lanes = first_agent(env), load_map(TOWN03).lanes
    start = next(lane for lane in sorted(lanes) if lanes[lane].exits)
    route = [start, lanes[start].exits[0]]
    env.set_agent_route(agent, route)
    assert list(env.get_agent_goal_state(agent)["route_lanes"]) == route


def test_a_bad_route_is_refused_and_changes_nothing(env):
    agent, lanes = first_agent(env), load_map(TOWN03).lanes
    before = list(env.get_agent_goal_state(agent)["route_lanes"])
    start = next(lane for lane in sorted(lanes) if lanes[lane].exits)
    stranger = next(lane for lane in sorted(lanes) if lane not in lanes[start].exits)
    too_long = [start] * (binding.MAX_ROUTE_LENGTH + 1)
    for route in (
        [start, stranger],
        [start] * 2,
        too_long,
        [2**31 - 1],
        [start + 2**32],
        [float(start)],
        [],
        [[start]],
    ):
        with pytest.raises(ValueError):
            env.set_agent_route(agent, route)
    assert list(env.get_agent_goal_state(agent)["route_lanes"]) == before


def test_jerk_model_copy_follows_the_engine():
    drive = PlannerDrive(**scene_settings(TOWN03, AGENTS, seed=1))
    try:
        drive.reset(seed=1)
        agents = [int(agent) for agent in drive.get_state()[0]["active_agent_indices"]]
        rng, compared = np.random.default_rng(0), 0
        for _ in range(60):
            before = [drive.get_agent_kinematics(agent) for agent in agents]
            actions = rng.uniform(-1.0, 1.0, drive.actions.shape).astype(np.float32)
            drive.step(actions)
            for slot, agent in enumerate(agents):
                after = drive.get_agent_kinematics(agent)
                if not is_driving(before[slot]) or not is_driving(after):
                    continue
                expected = step_jerk(
                    *(physical_state(before[slot]), actions[slot], before[slot]["wheelbase_m"]),
                    standstill_deadband_mps3=standstill_deadband(drive),
                    **actuation_limits(before[slot]),
                )
                if expected[StateCol.SPEED] < 0.0:
                    continue  # the planner scenes hold a policy vehicle at zero speed instead of reversing
                np.testing.assert_allclose(physical_state(after), expected, atol=1e-3)
                compared += 1
        assert compared > 100
    finally:
        drive.close()


def put_on_lane(env, agent, lane, distance_m, speed_mps, turned_rad=0.0):
    segment, share = lane.locate(distance_m)
    start, end = lane.points[segment], lane.points[segment + 1]
    (x, y, z), heading = start + share * (end - start), np.arctan2(end[1] - start[1], end[0] - start[0]) + turned_rad
    velocity = speed_mps * np.cos(heading), speed_mps * np.sin(heading)
    env.set_agent_states(*([value] for value in (agent, x, y, z, heading, *velocity, 0.0, 0.0)))


def route_from(lanes, *first_lanes):
    route = list(first_lanes)
    while len(route) < ROUTE_LANES:
        route.append(lanes[route[-1]].exits[0])
    return route


def approach_light(env, lane_idx, next_lane_idx, gap_m, speed_mps, town=TOWN05):
    """Drive one vehicle towards the end of a lane, on a route that continues there. Returns the vehicle."""
    agent, lanes = first_agent(env), load_map(town).lanes
    put_on_lane(env, agent, lanes[lane_idx], lanes[lane_idx].length_m - gap_m, speed_mps)
    env.step(np.zeros_like(env.actions))
    env.set_agent_route(agent, route_from(lanes, lane_idx, next_lane_idx))
    return agent


@pytest.fixture(scope="module")
def town05():
    drive = PlannerDrive(**scene_settings(TOWN05, AGENTS, seed=0))
    yield drive
    drive.close()


@pytest.mark.parametrize(("lane_idx", "next_lane_idx", "light"), TOWN05_LIGHTS)
def test_a_red_light_stops_a_lane_beside_its_painted_line(town05, lane_idx, next_lane_idx, light):
    town05.reset(seed=0)
    agent = approach_light(town05, lane_idx, next_lane_idx, gap_m=12.0, speed_mps=5.0)
    light_count = len(town05.get_pdm_plan(agent)["traffic_control_states"])
    town05.set_traffic_light_states([RED] * light_count)
    assert query_plan(town05, agent, {})["stop_light_idx"] == light


def test_the_scorer_lets_a_path_clear_a_yellow_light_unless_the_plan_stops_for_it(town05):
    lane_idx, next_lane_idx, light = TOWN05_LIGHTS[0]
    town05.reset(seed=0)
    agent = approach_light(town05, lane_idx, next_lane_idx, gap_m=12.0, speed_mps=8.0)
    light_count = len(town05.get_pdm_plan(agent)["traffic_control_states"])
    town05.set_traffic_light_states([0] * light_count)
    path = np.array(town05.get_pdm_plan(agent, horizon_s=8.0)["trajectory"])[: FAR_TICKS + 1]
    for state, expected in ((YELLOW, [False, True]), (RED, [True, True])):
        town05.set_traffic_light_states([state] * light_count)
        flags = [score_path(town05, agent, path, stop_light).flags for stop_light in (NO_LIGHT, light)]
        assert [bool(flag & RED_LIGHT) for flag in flags] == expected


def test_the_scorer_sees_a_red_line_before_the_lane_its_light_controls():
    drive = PlannerDrive(**scene_settings(TOWN04, 1, seed=0))
    try:
        drive.reset(seed=0)
        agent = approach_light(drive, *TOWN04_EARLY_LINE, gap_m=13.0, speed_mps=8.0, town=TOWN04)
        light_count = len(drive.get_pdm_plan(agent)["traffic_control_states"])
        drive.set_traffic_light_states([0] * light_count)
        path = np.array(drive.get_pdm_plan(agent, horizon_s=8.0)["trajectory"])[: FAR_TICKS + 1]
        assert not score_path(drive, agent, path).flags & RED_LIGHT
        drive.set_traffic_light_states([RED] * light_count)
        assert score_path(drive, agent, path).flags & RED_LIGHT
    finally:
        drive.close()


def test_a_driven_path_over_a_red_line_is_not_clear():
    drive = PlannerDrive(**scene_settings(TOWN04, 1, seed=0))
    try:
        drive.reset(seed=0)
        agent = approach_light(drive, *TOWN04_EARLY_LINE, gap_m=13.0, speed_mps=8.0, town=TOWN04)
        light_count = len(drive.get_pdm_plan(agent)["traffic_control_states"])
        drive.set_traffic_light_states([0] * light_count)
        path = np.array(drive.get_pdm_plan(agent)["trajectory"])[: FAR_TICKS + 1]
        assert is_clear_of_stop_lines(drive, agent, path)
        drive.set_traffic_light_states([RED] * light_count)
        assert not is_clear_of_stop_lines(drive, agent, path)
    finally:
        drive.close()


@pytest.mark.parametrize("gap_m", [25.0, 40.0])
def test_a_waiting_vehicle_sees_fast_oncoming_traffic(gap_m):
    drive = PlannerDrive(**scene_settings(TOWN03, 2, seed=0))
    try:
        drive.reset(seed=0)
        waiting, oncoming = (int(agent) for agent in drive.get_state()[0]["active_agent_indices"])
        lane = load_map(TOWN03).lanes[TOWN03_STRAIGHT_LANE]
        put_on_lane(drive, waiting, lane, 20.0, speed_mps=0.0)
        put_on_lane(drive, oncoming, lane, 20.0 + gap_m, speed_mps=20.0, turned_rad=np.pi)
        check = check_execution(drive, waiting, np.zeros(2, np.float32), None, None)
        assert check.violation == "projected_collision"
    finally:
        drive.close()


def test_a_plan_ends_on_the_last_tick_within_its_horizon():
    drive = PlannerDrive(map_dir=TOWN03, dt=0.3, **SMALL_SCENE)
    try:
        drive.reset(seed=0)
        plan = drive.get_pdm_plan(first_agent(drive), horizon_s=1.0)
        assert plan["valid"], plan["invalid_reason"]
        assert plan["trajectory"][-1][PlanCol.TIME] == pytest.approx(0.9)
    finally:
        drive.close()


def test_an_unusable_engine_is_refused():
    with pytest.raises(ValueError, match="route goals"):
        PlannerDrive(map_dir=TOWN03, **{**SMALL_SCENE, "goal_source": "map"})
    drive = Drive(map_dir=TOWN03, **SMALL_SCENE)
    try:
        with pytest.raises(RuntimeError, match="do not match"):
            binding.create_world(drive.c_envs, 2 * drive.dt, drive.num_agents)
    finally:
        drive.close()


def test_a_closed_engine_is_reported():
    drive = PlannerDrive(map_dir=TOWN03, **SMALL_SCENE)
    drive.close()
    with pytest.raises(RuntimeError, match="closed"):
        drive.get_agent_kinematics(0)


def test_an_unknown_vehicle_is_refused(env):
    for query in (env.get_agent_kinematics, env.get_agent_goal_state, env.get_pdm_plan):
        for agent in (-1, 10**6):
            with pytest.raises(ValueError, match="no agent"):
                query(agent)


def test_a_reset_forgets_an_installed_route():
    drive = PlannerDrive(map_dir=TOWN03, **SMALL_SCENE)
    try:
        drive.reset(seed=0)
        route = [drive.get_agent_kinematics(0)["current_lane_idx"]]
        drive.set_agent_route(0, route)
        assert drive.get_agent_goal_state(0)["route_lanes"] == route
        drive.reset(seed=1)
        assert len(drive.get_agent_goal_state(0)["route_lanes"]) > 1
    finally:
        drive.close()


def test_progress_is_the_forecast_distance():
    poses = np.zeros((3, len(PlanCol)))
    poses[-1, [PlanCol.X, PlanCol.Y]] = 3.0, 4.0
    assert ExecutionCheck(0, 0, None, poses).progress_m == 5.0
    assert ExecutionCheck(None, None, "projection_unavailable", None).progress_m == 0.0


def test_a_vehicle_decides_once_per_yellow_phase(town05):
    lane_idx, next_lane_idx, light = TOWN05_LIGHTS[0]
    town05.reset(seed=0)
    agent = approach_light(town05, lane_idx, next_lane_idx, gap_m=12.0, speed_mps=5.0)
    light_count = len(town05.get_pdm_plan(agent)["traffic_control_states"])
    town05.set_traffic_light_states([YELLOW] * light_count)
    memory = {}
    first = query_plan(town05, agent, memory)
    assert [light_idx for light_idx, _onset in memory] == [light]
    assert (first["stop_light_idx"] == light) == memory[next(iter(memory))]
    opposite = {key: not stop for key, stop in memory.items()}
    assert query_plan(town05, agent, opposite)["stop_light_idx"] != first["stop_light_idx"]
    assert len(opposite) == 1


def scene_with(town=TOWN03, agent_count=1, seed=0, engine=PlannerDrive):
    drive = engine(**scene_settings(town, agent_count, seed))
    drive.reset(seed=seed)
    return drive


def positions(env):
    state = env.get_global_agent_state()
    return np.column_stack([state["x"], state["y"]])


def test_the_planner_engine_moves_vehicles_like_the_plain_one():
    tracks = {}
    for engine in (Drive, PlannerDrive):
        drive, rng = scene_with(agent_count=AGENTS, engine=engine), np.random.default_rng(0)
        try:
            tracks[engine] = []
            for _ in range(40):
                actions = rng.uniform((0.0, -0.2), (0.5, 0.2), drive.actions.shape).astype(np.float32)
                drive.step(actions)
                tracks[engine].append(positions(drive))
        finally:
            drive.close()
    np.testing.assert_array_equal(tracks[Drive], tracks[PlannerDrive])


@pytest.mark.parametrize(("engine", "stands"), [(PlannerDrive, True), (Drive, False)])
def test_full_braking_holds_a_standing_vehicle(engine, stands):
    drive = scene_with(engine=engine)
    try:
        put_on_lane(drive, first_agent(drive), load_map(TOWN03).lanes[TOWN03_STRAIGHT_LANE], 20.0, speed_mps=0.0)
        start, brake = positions(drive), np.zeros_like(drive.actions)
        brake[:, 0] = -1.0
        for _ in range(20):
            drive.step(brake)
        assert (np.abs(positions(drive) - start).max() == 0.0) == stands
        assert brake[0, 0] == -1.0
    finally:
        drive.close()


def test_a_forecast_is_what_the_engine_drives():
    drive = scene_with()
    try:
        agent, lanes = first_agent(drive), load_map(TOWN03).lanes
        put_on_lane(drive, agent, lanes[TOWN03_STRAIGHT_LANE], 5.0, speed_mps=6.0)
        drive.set_agent_route(agent, route_from(lanes, TOWN03_STRAIGHT_LANE))
        plan = drive.get_pdm_plan(agent)
        reference = np.array(plan["trajectory"])
        reference[:, [PlanCol.X, PlanCol.Y]] -= plan["world_origin_xy_m"]
        _, commands, states = project_reference(drive, agent, physical_state(plan), reference, stop_brake_tick=30)
        for command, expected in zip(commands[:60], states[:60], strict=True):
            drive.step(command[None])
            np.testing.assert_allclose(physical_state(drive.get_agent_kinematics(agent)), expected[: StateCol.Z])
        assert expected[StateCol.SPEED] == 0.0
    finally:
        drive.close()


def test_a_plan_accelerates_no_harder_than_the_engine():
    drive = scene_with()
    try:
        agent, lanes = first_agent(drive), load_map(TOWN03).lanes
        put_on_lane(drive, agent, lanes[TOWN03_STRAIGHT_LANE], 5.0, speed_mps=3.0)
        drive.set_agent_route(agent, route_from(lanes, TOWN03_STRAIGHT_LANE))
        speeds = np.array(drive.get_pdm_plan(agent)["trajectory"])[:, PlanCol.SPEED]
        assert 1.0 < np.diff(speeds).max() / drive.dt <= ENGINE_ACCELERATION_MPS2
    finally:
        drive.close()


def test_an_installed_route_gets_its_own_goals():
    drive = scene_with()
    try:
        agent, lanes = first_agent(drive), load_map(TOWN03).lanes
        put_on_lane(drive, agent, lanes[TOWN03_STRAIGHT_LANE], 5.0, speed_mps=0.0)
        before = drive.get_agent_goal_state(agent)["goals_world_xyz"]
        route = route_from(lanes, TOWN03_STRAIGHT_LANE)
        drive.set_agent_route(agent, route)
        after = drive.get_agent_goal_state(agent)
        assert after["goals_world_xyz"] != before
        assert set(after["goal_lanes"]) <= set(route)
    finally:
        drive.close()


def test_the_lane_label_follows_the_route_at_once(monkeypatch):
    lanes = load_map(TOWN03).lanes
    forks = [
        (lane, following)
        for lane in sorted(lanes)
        if len(lanes[lane].exits) > 1 and lanes[lane].length_m > FORK_LANE_M
        for following in lanes[lane].exits
        if lanes[following].length_m > FORK_LANE_M
    ][:FORKS]
    late = {}
    for label in ("planner", "engine"):
        if label == "engine":
            monkeypatch.setattr(native_library(), "update_after_step", lambda _world: None)
            monkeypatch.setattr(native_library(), "update_after_placement", lambda *_arguments: None)
        drive = scene_with()
        try:
            agent = first_agent(drive)
            late[label] = 0
            for lane, following in forks:
                drive.reset(seed=0)
                put_on_lane(drive, agent, lanes[lane], lanes[lane].length_m - 3.0, speed_mps=5.0)
                drive.step(np.zeros_like(drive.actions))
                drive.set_agent_route(agent, [lane, following])
                put_on_lane(drive, agent, lanes[following], 0.5, speed_mps=5.0)
                drive.step(np.zeros_like(drive.actions))
                late[label] += drive.get_agent_kinematics(agent)["current_lane_idx"] != following
        finally:
            drive.close()
    assert late["planner"] == 0 < late["engine"]


def test_a_plan_clears_a_yellow_light_it_cannot_stop_for():
    lane_idx, next_lane_idx, _ = TOWN05_LIGHTS[0]
    drive = scene_with(TOWN05)
    try:
        agent = approach_light(drive, lane_idx, next_lane_idx, gap_m=6.0, speed_mps=10.0)
        light_count = len(drive.get_pdm_plan(agent)["traffic_control_states"])
        final_speed_mps = {}
        for state in (YELLOW, RED):
            drive.set_traffic_light_states([state] * light_count)
            final_speed_mps[state] = drive.get_pdm_plan(agent)["trajectory"][-1][PlanCol.SPEED]
        assert final_speed_mps[RED] == pytest.approx(0.0, abs=0.1)
        assert final_speed_mps[YELLOW] > 1.0
    finally:
        drive.close()


@pytest.mark.parametrize("start_m", [4.0, 7.0])
def test_a_plan_sees_a_vehicle_behind_a_step_in_the_road_height(start_m):
    drive = scene_with(agent_count=2)
    try:
        lanes, zero = load_map(TOWN03).lanes, np.zeros_like(drive.actions)
        agent, other = (int(index) for index in drive.get_state()[0]["active_agent_indices"])
        travelled = []
        for lane, distance_m in ((TOWN03_STRAIGHT_LANE, 20.0), (TOWN03_HEIGHT_STEP_LANE, start_m + 15.0)):
            drive.reset(seed=0)
            put_on_lane(drive, agent, lanes[TOWN03_HEIGHT_STEP_LANE], start_m, speed_mps=8.0)
            put_on_lane(drive, other, lanes[lane], distance_m, speed_mps=0.0)
            drive.step(zero)
            drive.set_agent_route(agent, route_from(lanes, TOWN03_HEIGHT_STEP_LANE))
            plan = np.array(drive.get_pdm_plan(agent, horizon_s=4.0)["trajectory"])
            travelled.append(np.hypot(*(plan[-1] - plan[0])[[PlanCol.X, PlanCol.Y]]))
        free_m, blocked_m = travelled
        assert blocked_m < 15.0 < free_m
    finally:
        drive.close()


def test_the_vehicle_state_agrees_with_its_motion():
    drive = scene_with(agent_count=AGENTS, seed=3)
    try:
        agents = [int(agent) for agent in drive.get_state()[0]["active_agent_indices"]]
        rng, before, compared = np.random.default_rng(0), {}, 0
        for _ in range(30):
            drive.step(rng.uniform(-0.3, 0.6, drive.actions.shape).astype(np.float32))
            for agent in agents:
                now, last = drive.get_agent_kinematics(agent), before.get(agent)
                before[agent] = now
                if last is None or not is_driving(now) or min(now["speed_signed_mps"], last["speed_signed_mps"]) < 1.0:
                    continue
                for value, rate in (
                    ("native_local_xy", "velocity_world_xy"),
                    ("speed_signed_mps", "accel_long_mps2"),
                ):
                    change = np.subtract(now[value], last[value]) / drive.dt
                    np.testing.assert_allclose(change, np.add(now[rate], last[rate]) / 2, atol=0.01)
                compared += 1
        assert compared > 50
    finally:
        drive.close()
