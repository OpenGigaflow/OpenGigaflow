"""Rules and geometry of the planner modules, without a simulated scene."""

import hashlib
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opengigaflow.planners import checkpoints
from opengigaflow.planners.layout import PLAN_COLUMNS, PLAN_ROWS, PLAN_XY, TICK_S, BoxCol, PlanCol, StateCol
from opengigaflow.planners.native.execution import ExecutionCheck
from opengigaflow.planners.pdm_hybrid.features import (
    CENTERLINE_POINTS,
    FUTURE_TIMES_S,
    HISTORY_FRAMES,
    HistoryFrame,
    ModelInput,
    build_model_input,
)
from opengigaflow.planners.pdm_hybrid.fusion import NATIVE_PREFIX_S, fuse
from opengigaflow.planners.pdm_hybrid.model import PDMOffsetModel
from opengigaflow.planners.pdm_hybrid.planner import PDMHybridPlanner
from opengigaflow.planners.pdm_hybrid.poses import from_frame, interpolate_poses, shift_along_heading, to_frame
from opengigaflow.planners.pdm_hybrid.selector import CommandSelector, Decision
from opengigaflow.planners.sah_drive import sampler as sah_sampler
from opengigaflow.planners.sah_drive.ddim import DDIM
from opengigaflow.planners.sah_drive.denoiser import NOISE_LEVELS
from opengigaflow.planners.sah_drive.forecast import NearResult
from opengigaflow.planners.sah_drive.geometry import (
    HISTORY_INTERVAL_S,
    HISTORY_SAMPLES,
    MotionCol,
    aged_path,
    blend_paths,
    drivable_paths,
    model_history,
)
from opengigaflow.planners.sah_drive.scorer import LIGHT_CLEAR
from opengigaflow.planners.sah_drive.switch import (
    ACCEPTABLE_POINTS,
    CALM_REFRESHES,
    MAX_LEADS,
    TRAPPED_REFRESHES,
    Switch,
    proposal_share,
    updated_weight,
)
from opengigaflow.planners.sah_drive.vehicle import WARMUP_TICKS, Proposal, VehicleSwitch
from opengigaflow.planners.tracking.jerk_dynamics import STEERING_LIMIT_RAD, command_for, step_jerk
from opengigaflow.planners.tracking.retime import retime
from opengigaflow.planners.tracking.speed_cap import cap_speed
from opengigaflow.planners.tracking.tracker import Tracking
from opengigaflow.planners.world import placement
from opengigaflow.planners.world.background import BackgroundDrivers, Driver
from opengigaflow.planners.world.clearance import contact_times
from opengigaflow.planners.world.fleet import SlotPlan
from opengigaflow.planners.world.judge import NEAR_ROUTE_M, OFF_ROUTE_TICKS, SlotJudge, Task
from opengigaflow.planners.world.map_index import Lane, load_map
from opengigaflow.planners.world.placement import DENSITIES, ROUTE_M, Gathering, Place, random_route
from opengigaflow.planners.world.red_light import RED, YELLOW, classify_red_flag
from opengigaflow.planners.world.route import start_distance
from opengigaflow.planners.world.route_path import braking_distance
from opengigaflow.planners.world.settings import ENGINE_SETTINGS, SCENARIO_TICKS
from planner_helpers import TOWN03, TOWN03_STRAIGHT_LANE, random_denoiser_weights


AXLE_M, WHEELBASE_M = 1.4, 2.8
LIMITS = {"max_speed_mps": 20.0, "c_throttle": 1.0, "c_steer": 1.0, "c_acc": 1.0}
CAR = np.array([4.7, 1.7])


def straight_plan(speeds_mps, heading=0.0):
    """Plan along one heading with the given speed at every row."""
    speeds = np.broadcast_to(np.asarray(speeds_mps, float), (PLAN_ROWS,))
    travelled = np.r_[0.0, np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * TICK_S)]
    plan = np.zeros((PLAN_ROWS, PLAN_COLUMNS))
    plan[:, PlanCol.TIME] = np.arange(PLAN_ROWS) * TICK_S
    plan[:, PlanCol.X], plan[:, PlanCol.Y] = travelled * np.cos(heading), travelled * np.sin(heading)
    plan[:, PlanCol.HEADING], plan[:, PlanCol.SPEED] = heading, speeds
    return plan


def test_retiming_keeps_a_plan_the_vehicle_can_already_follow():
    plan = straight_plan(8.0)
    retimed, brake_tick = retime(plan, 8.0, 0.0, max_speed_mps=20.0)
    np.testing.assert_allclose(retimed, plan, atol=1e-3)
    assert brake_tick is None


def test_retiming_stops_on_the_path_of_a_plan_that_stops():
    plan = straight_plan(np.maximum(8.0 - 2.0 * np.arange(PLAN_ROWS) * TICK_S, 0.0))
    retimed, _ = retime(plan, 8.0, -2.0, max_speed_mps=20.0)
    assert retimed[-1, PlanCol.SPEED] == pytest.approx(0.0, abs=1e-3)
    assert retimed[-1, PlanCol.X] <= plan[-1, PlanCol.X] + 1e-3
    assert (np.diff(retimed[:, PlanCol.X]) >= -1e-9).all()


def test_retiming_refuses_another_clock():
    plan = straight_plan(8.0)
    plan[:, PlanCol.TIME] *= 2
    with pytest.raises(ValueError, match="sampled every"):
        retime(plan, 8.0, 0.0, max_speed_mps=20.0)


def test_speed_cap_lowers_only_what_exceeds_the_native_plan():
    native, fast = straight_plan(6.0), straight_plan(9.0)
    capped = cap_speed(fast, native)
    np.testing.assert_allclose(capped[:, PlanCol.SPEED], 6.0)
    np.testing.assert_array_equal(capped[:, PLAN_XY], fast[:, PLAN_XY])
    np.testing.assert_array_equal(cap_speed(native, native), native)


def test_one_tick_command_reaches_what_it_asks_for():
    state = np.array([0.0, 0.0, 0.3, 8.0, 0.5, 0.0, 0.0], np.float32)
    after = step_jerk(state, command_for(state, 0.8, 0.02, WHEELBASE_M, **LIMITS), WHEELBASE_M, **LIMITS)
    assert after[StateCol.ACCEL_LONG] == pytest.approx(0.8, abs=1e-5)
    assert after[StateCol.STEERING] == pytest.approx(0.002, abs=1e-5)


def test_jerk_model_stops_at_the_steering_limit_and_refuses_bad_input():
    state = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, STEERING_LIMIT_RAD], np.float32)
    after = step_jerk(state, np.array([0.0, 1.0]), WHEELBASE_M, **LIMITS)
    assert after[StateCol.STEERING] <= np.float32(STEERING_LIMIT_RAD)
    for action in ([2.0, 0.0], [np.nan, 0.0], [0.0]):
        with pytest.raises(ValueError):
            step_jerk(state, np.array(action), WHEELBASE_M, **LIMITS)


def test_frames_are_inverse_to_each_other():
    origin = np.array([10.0, -4.0, 2.5])
    poses = np.array([[1.0, 2.0, 0.1], [-3.0, 5.0, -3.0]])
    np.testing.assert_allclose(from_frame(origin, to_frame(origin, poses)), poses, atol=1e-12)


def test_fusion_returns_the_native_plan_when_the_model_changes_nothing():
    native = straight_plan(8.0, heading=0.4)
    center = native[:, [PlanCol.X, PlanCol.Y, PlanCol.HEADING]]
    learned = interpolate_poses(native[:, PlanCol.TIME], shift_along_heading(center, -AXLE_M), FUTURE_TIMES_S)
    np.testing.assert_allclose(fuse(native, learned, AXLE_M), native, atol=1e-9)
    learned[:, 1] += 1.0
    fused = fuse(native, learned, AXLE_M)
    prefix = native[:, PlanCol.TIME] <= NATIVE_PREFIX_S
    np.testing.assert_array_equal(fused[prefix], native[prefix])
    assert fused[-1, PlanCol.Y] == pytest.approx(native[-1, PlanCol.Y] + 1.0)


def test_model_inputs_describe_the_last_two_seconds_and_the_plan():
    plan = straight_plan(8.0, heading=0.4)
    direction = np.array([np.cos(0.4), np.sin(0.4)])
    ages_s = np.arange(1 - HISTORY_FRAMES, 1) * TICK_S
    history = [
        HistoryFrame(age_s, np.r_[8.0 * age_s * direction, 0.4], 8.0 * direction, (0.5, 0.0), AXLE_M)
        for age_s in ages_s
    ]
    route = np.column_stack([np.arange(-5.0, 150.0)[:, None] * direction, np.full(155, 0.4)])
    model_input = build_model_input(history, {"trajectory": plan, "centerline_world_se2": route})
    features = model_input.features
    np.testing.assert_allclose(features["ego_position"][:, 0], 8.0 * ages_s[::2], atol=1e-5)
    np.testing.assert_allclose(features["ego_velocity"], np.tile([8.0, 0.0, 0.0], (11, 1)), atol=1e-5)
    np.testing.assert_allclose(features["ego_acceleration"][:, 0], 0.5, atol=1e-5)
    np.testing.assert_allclose(features["planner_trajectory"][:, 0], 8.0 * FUTURE_TIMES_S, atol=1e-4)
    np.testing.assert_allclose(features["planner_centerline"][:, 0], np.arange(CENTERLINE_POINTS), atol=1e-4)


def test_diffusion_history_is_relative_to_the_current_pose():
    motion = np.zeros((WARMUP_TICKS, len(MotionCol)))
    motion[:, MotionCol.Y] = 6.0 * np.arange(WARMUP_TICKS) * TICK_S
    motion[:, MotionCol.YAW], motion[:, MotionCol.VX] = np.pi / 2, 6.0
    history = model_history(motion)
    ages_s = np.arange(1 - HISTORY_SAMPLES, 1) * HISTORY_INTERVAL_S
    np.testing.assert_allclose(history[:, MotionCol.X], 6.0 * ages_s, atol=1e-5)
    np.testing.assert_allclose(np.delete(history, MotionCol.X, axis=1), 0.0, atol=1e-5)


def test_the_hybrid_path_carries_the_learned_correction():
    native = straight_plan(8.0)
    planner = object.__new__(PDMHybridPlanner)
    forward = np.column_stack([8.0 * FUTURE_TIMES_S, np.ones(len(FUTURE_TIMES_S)), np.zeros(len(FUTURE_TIMES_S))])
    planner.learned = {0: forward}
    plan = {"valid": True, "trajectory": native}
    planned = SlotPlan(plan, ModelInput({}, np.array([-AXLE_M, 0.0, 0.0]), AXLE_M))
    assert planner.trajectory(0, planned)[-1, PlanCol.Y] == pytest.approx(1.0)
    np.testing.assert_array_equal(planner.trajectory(0, SlotPlan(plan)), native)
    assert planner.trajectory(0, SlotPlan({"valid": False})) is None


def test_sampled_poses_become_a_path_of_the_vehicle_centre():
    hybrid = straight_plan(5.0, heading=0.4)
    kinematics = {"heading_rad": 0.4, "rear_axle_to_center_m": AXLE_M, "wheelbase_m": WHEELBASE_M}
    kinematics["native_local_xy"] = hybrid[0, PLAN_XY]
    forward = np.column_stack([5.0 * FUTURE_TIMES_S, np.zeros((len(FUTURE_TIMES_S), 2))])
    (path,) = drivable_paths(forward[None], kinematics, hybrid)
    np.testing.assert_allclose(path, hybrid, atol=1e-9)
    np.testing.assert_allclose(aged_path(path, 5, hybrid)[1:, PlanCol.SPEED], 5.0)
    assert blend_paths(hybrid, path, 1, AXLE_M) is path
    shifted = path.copy()
    shifted[:, PlanCol.Y] += 1.0
    halfway = blend_paths(hybrid, shifted, 0.5, AXLE_M)
    np.testing.assert_allclose(halfway[1:, PlanCol.Y] - hybrid[1:, PlanCol.Y], 0.5)


def test_switch_prefers_the_better_planner_and_returns_at_a_light():
    switch = Switch()
    switch.update(hybrid_points=60.0, proposal_points=90.0, leads=0, light_not_green=False)
    assert switch.use_proposals
    switch.update(hybrid_points=95.0, proposal_points=60.0, leads=0, light_not_green=False)
    assert not switch.use_proposals
    switch = Switch(hybrid_weight=0.2, proposal_weight=0.9)
    switch.update(hybrid_points=90.0, proposal_points=95.0, leads=0, light_not_green=True)
    assert not switch.use_proposals


def test_switch_in_a_queue_waits_until_the_vehicle_is_trapped():
    switch, states = Switch(), []
    for _ in range(TRAPPED_REFRESHES):
        switch.update(hybrid_points=60.0, proposal_points=60.0, leads=MAX_LEADS + 1, light_not_green=False)
        states.append(switch.use_proposals)
    assert states == [False] * (TRAPPED_REFRESHES - 1) + [True]
    switch.release()
    assert (switch.use_proposals, switch.poor_refreshes) == (False, 0)


def test_switch_returns_to_the_hybrid_path_after_calm_refreshes():
    switch, states = Switch(use_proposals=True), []
    for _ in range(CALM_REFRESHES + 1):
        switch.update(95.0, ACCEPTABLE_POINTS, leads=0, light_not_green=False)
        states.append(switch.use_proposals)
    assert states == [True] * CALM_REFRESHES + [False]


@pytest.mark.parametrize("clear", [True, False])
def test_a_proposal_is_driven_only_when_its_forecast_is_clear(clear):
    path, proposed, usual = straight_plan(5.0), np.array([0.5, 0.1]), np.array([-0.2, 0.0])
    forecaster = SimpleNamespace(
        selector=SimpleNamespace(origin=np.zeros(2)),
        kinematics={"rear_axle_to_center_m": AXLE_M},
        near=lambda _path: NearResult(clear, Tracking(proposed, path, None)),
    )
    vehicle = VehicleSwitch((0, 0), surroundings=(0, LIGHT_CLEAR), switch=Switch(use_proposals=True))
    vehicle.motion.extend(np.zeros((WARMUP_TICKS, len(MotionCol))))
    vehicle.proposal = Proposal(tick=20, path=path, candidate=3, points=90.0, hybrid_points=60.0)
    baseline = Decision(usual, path, None, ExecutionCheck(0, 0, None, None))
    np.testing.assert_array_equal(vehicle.choose(21, forecaster, baseline, path), proposed if clear else usual)
    assert [(record.proposal_candidate, record.driven_share) for record in vehicle.records] == [(3, 1.0)] * clear


def test_switch_weights_and_shares_stay_between_zero_and_one():
    weight = 0.5
    for points in (100.0, 100.0, 0.0, 85.0, 86.0):
        weight = updated_weight(weight, points)
        assert 0.0 <= weight <= 1.0
    assert updated_weight(0.5, 85.0) == 0.5
    assert proposal_share(80.0, 80.0) == 0.5
    assert proposal_share(90.0, 80.0) > 0.99 and proposal_share(80.0, 90.0) < 0.01


def test_last_denoising_step_recovers_the_clean_sample():
    ddim = DDIM(NOISE_LEVELS, 20, torch.device("cpu"))
    assert list(ddim.levels) == list(range(95, -1, -5))
    clean, noise = torch.tensor([[0.3, -0.7]]), torch.tensor([[1.0, -2.0]])
    noisy = ddim.cumulative[0].sqrt() * clean + (1 - ddim.cumulative[0]).sqrt() * noise
    torch.testing.assert_close(ddim.step(noise, 0, noisy, torch.zeros(1, 2)), clean)
    for steps in (0, NOISE_LEVELS + 1):
        with pytest.raises(ValueError):
            DDIM(NOISE_LEVELS, steps, torch.device("cpu"))


def test_candidates_of_a_vehicle_do_not_depend_on_the_others(monkeypatch):
    monkeypatch.setattr(sah_sampler, "load_lightning_weights", random_denoiser_weights)
    sampler = sah_sampler.DiffusionSampler("unused", candidates=4, ddim_steps=5)
    first, second = np.zeros((2, HISTORY_SAMPLES, len(MotionCol)))
    second[:, MotionCol.VX] = 1.0
    together = sampler.sample([first, second], [(0, 7), (0, 8)], tick=5)
    assert together.shape[:2] == (2, 4)
    np.testing.assert_allclose(together[1], sampler.sample([second], [(0, 8)], tick=5)[0], atol=1e-4)
    assert not np.allclose(together[1], sampler.sample([second], [(0, 8)], tick=10)[0])


def test_contact_times_of_two_boxes():
    own, still = np.r_[0.0, 0.0, 0.0, 0.0, CAR], np.zeros((1, 2))
    ahead, beside = np.r_[14.7, 0.0, 0.0, 0.0, CAR], np.r_[0.0, 3.0, 0.0, 0.0, CAR]
    assert contact_times(own, np.array([5.0, 0.0]), ahead[None], still)[0] == pytest.approx(2.0)
    assert contact_times(own, np.array([-5.0, 0.0]), ahead[None], still)[0] == np.inf
    assert contact_times(own, np.array([5.0, 0.0]), beside[None], still)[0] == np.inf
    assert contact_times(own, np.zeros(2), own[None], still)[0] == 0.0


def test_braking_distance_ends_at_the_stop():
    np.testing.assert_allclose(braking_distance(6.0, 3.0, np.array([0.0, 1.0, 2.0, 9.0])), [0.0, 4.5, 6.0, 6.0])


def test_red_flag_labels_follow_the_lights_of_the_own_lane():
    own, approach, states = {1: [0]}, {2: [0, 1]}, [RED, YELLOW]
    assert classify_red_flag(own, approach, states, [1]) == "OWN_LANE_RED"
    assert classify_red_flag(own, approach, states, [2]) == "OWN_APPROACH_MIXED"
    assert classify_red_flag(own, approach, states, [3]) == "NO_CONTROLLED_LANE"
    assert classify_red_flag(own, approach, [YELLOW, YELLOW], [1]) == "OWN_LANE_YELLOW"


def test_checkpoint_loader_refuses_other_files_and_code(tmp_path):
    path = tmp_path / "weights.ckpt"
    path.write_bytes(b"not the release")
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoints.load_lightning_weights(path, "0" * 64)
    path.write_bytes(pickle.dumps(print))
    with path.open("rb") as stream, pytest.raises(pickle.UnpicklingError, match="builtins.print"):
        checkpoints.RestrictedUnpickler(stream).load()


def test_manifest_loads_matching_weights_only(tmp_path):
    torch.save(PDMOffsetModel().state_dict(), tmp_path / "tuned.pt")
    digest = hashlib.sha256((tmp_path / "tuned.pt").read_bytes()).hexdigest()
    manifest = tmp_path / "tuned.json"
    manifest.write_text(json.dumps({"weights_file": "tuned.pt", "weights_sha256": digest}))
    checkpoints.frozen(PDMOffsetModel(), checkpoints.load_manifest_weights(manifest))
    for broken in (
        {"weights_file": "tuned.pt"},
        {"weights_file": "../tuned.pt", "weights_sha256": digest},
        {"weights_file": "none.pt", "weights_sha256": digest},
        {"weights_file": "tuned.pt", "weights_sha256": "0" * 64},
        {"weights_file": 5, "weights_sha256": digest},
        {"weights_file": "tuned.pt", "weights_sha256": 5},
        ["tuned.pt", digest],
    ):
        manifest.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            checkpoints.load_manifest_weights(manifest)


def test_a_manifest_file_must_hold_tensors(tmp_path):
    (tmp_path / "text.pt").write_text("not a tensor file")
    digest = hashlib.sha256((tmp_path / "text.pt").read_bytes()).hexdigest()
    (tmp_path / "text.json").write_text(json.dumps({"weights_file": "text.pt", "weights_sha256": digest}))
    with pytest.raises(ValueError, match="tensors only"):
        checkpoints.load_manifest_weights(tmp_path / "text.json")


def test_weights_must_fit_the_model_and_be_finite():
    weights = PDMOffsetModel().state_dict()
    for nested in ({"state_dict": weights}, [weights]):
        with pytest.raises(ValueError, match="flat dictionary"):
            checkpoints.frozen(PDMOffsetModel(), nested)
    with pytest.raises(ValueError, match="do not fit"):
        checkpoints.frozen(PDMOffsetModel(), dict(list(weights.items())[1:]))
    name = next(iter(weights))
    with pytest.raises(ValueError, match="nonfinite"):
        checkpoints.frozen(PDMOffsetModel(), {**weights, name: torch.full_like(weights[name], torch.nan)})


def judged_drive(sideways_m, lane=TOWN03_STRAIGHT_LANE, flag=None, ticks=OFF_ROUTE_TICKS):
    """Outcomes of a drive beside the centre of a straight lane at 10 m/s; the flag is raised on the last tick."""
    centre = load_map(TOWN03).lanes[TOWN03_STRAIGHT_LANE].points[:, :2]
    along = (centre[-1] - centre[0]) / np.linalg.norm(centre[-1] - centre[0])
    kinematics = {"current_lane_idx": lane, "traffic_control_states": [], "mask": 1, "removed": 0, "stopped": 0}
    kinematics |= {"autoreset_pending": 0, "collision": 0, "offroad": 0, "red_light": 0, "stop_sign": 0}
    judge, outcomes = None, []
    for tick in range(ticks + 1):
        xy = centre[0] + 10.0 * tick * TICK_S * along + sideways_m * np.array([-along[1], along[0]])
        kinematics["state"] = np.r_[xy, 0.0, 10.0, 0.0, 0.0, 0.0]
        if judge is None:
            judge = SlotJudge(TOWN03, Task([TOWN03_STRAIGHT_LANE], centre[0] + 50.0 * along, 50.0), kinematics)
            continue
        if flag is not None and tick == ticks:
            kinematics[flag] = 1
        outcomes.append(judge.step(kinematics))
    return outcomes


def test_a_vehicle_is_off_its_route_only_when_it_is_away_from_it():
    other_lane = -1
    assert set(judged_drive(0.5, other_lane)) == {None}  # merging lanes: the engine names the other one
    assert judged_drive(2 * NEAR_ROUTE_M, other_lane) == [None] * (OFF_ROUTE_TICKS - 1) + ["OFF_ROUTE"]
    assert set(judged_drive(2 * NEAR_ROUTE_M)) == {None}


def test_the_judge_reports_goals_and_infractions():
    assert judged_drive(0.0, ticks=60).index("GOAL") == 44  # 5 m before the goal at 50 m, after 45 ticks
    for flag, outcome in (("collision", "COLLISION"), ("offroad", "OFFROAD"), ("removed", "REMOVED")):
        assert judged_drive(0.0, flag=flag, ticks=5) == [None] * 4 + [outcome]


def test_background_vehicles_drive_slowly_or_break_down():
    lane = load_map(TOWN03).lanes[TOWN03_STRAIGHT_LANE]
    kinematics = {"current_lane_idx": TOWN03_STRAIGHT_LANE, "speed_signed_mps": 10.0}
    kinematics |= {
        "accel_long_mps2": 0.0,
        "accel_lat_mps2": 0.0,
        "center_world_xyz": lane.points[len(lane.points) // 3],
    }
    env = SimpleNamespace(map_files=[TOWN03], masks=[1, 1, 1], get_agent_kinematics=lambda _agent: kinematics)
    background = BackgroundDrivers([], seed=0)
    background.drivers = {slot: Driver(role, 0.3, 2, 2.0) for slot, role in enumerate(("slow", "blocker", "native"))}
    commands = []
    for _ in range(2):
        actions = np.full((3, 2), 0.5)
        background.limit(env, [0, 1, 2], actions)
        commands.append(actions[:, 0])
    assert commands[0][0] < 0.0 and list(commands[0][1:]) == [0.5, 0.5]
    assert commands[1][1] < 0.0 and commands[1][2] == 0.5
    assert background.drivers[1].stopping


def lane_of(length_m, exits):
    points = np.array([[0.0, 0.0, 0.0], [length_m, 0.0, 0.0]])
    return Lane(points, np.array([length_m]), np.array([0.0, length_m]), length_m, exits, [], 10.0, False)


def test_a_start_route_lasts_a_whole_episode_where_the_road_does():
    rng = np.random.default_rng(0)
    ring = {0: lane_of(300.0, [1]), 1: lane_of(300.0, [0])}
    route = random_route(0, 0.0, rng, ring)
    assert route[:4] == [0, 1, 0, 1] and 300.0 * len(route) >= ROUTE_M
    assert ROUTE_M >= ENGINE_SETTINGS["max_speed_mps"] * SCENARIO_TICKS * TICK_S
    assert random_route(0, 0.0, rng, {0: lane_of(100.0, [])}) is None


def test_a_route_that_passes_its_start_again_starts_at_the_first_pass():
    points = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [100.0, 90.0], [48.0, 90.0], [48.0, 0.1], [48.0, -50.0]])
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    assert start_distance(points, arc, 3, np.array([48.0, 0.0])) == 50.0


def test_a_rejected_vehicle_without_a_new_place_is_reported(monkeypatch):
    gathering = object.__new__(Gathering)
    gathering.agents, gathering.density, gathering.rng = [0, 1, 2], DENSITIES["flow"], np.random.default_rng(0)
    gathering.index, gathering.counts = None, {}
    gathering.env = SimpleNamespace(recompute_observations=lambda: None)
    gathering.boxes = SimpleNamespace(poses=np.ones((3, len(BoxCol))))
    rounds = iter([[1, 2], []])  # vehicles 1 and 2 are rejected; then only vehicle 1 finds another place
    places = iter([Place(0, 0, []), Place(1, 0, []), Place(2, 0, []), Place(1, 0, []), None, None])
    monkeypatch.setattr(placement, "candidate_places", lambda *_: [])
    monkeypatch.setattr(gathering, "_claim", lambda _slot, _places: next(places))
    monkeypatch.setattr(gathering, "_install", lambda _placed: next(rounds))
    monkeypatch.setattr(gathering, "_stop_short_of_spawns", lambda _slots: None)
    monkeypatch.setattr(gathering, "_check_clear_of_spawns", lambda _slots: None)
    assert gathering.run() == {2}


def test_a_command_that_hits_something_is_replaced(monkeypatch):
    def screened(action, _tracking, source="plan"):
        violation = "projected_collision" if source == "plan" else None
        return Decision(action, None, None, ExecutionCheck(0, 5, violation, np.zeros((2, PLAN_COLUMNS))), source)

    selector = object.__new__(CommandSelector)
    selector.plan, selector.native, selector.state = {"speed_signed_mps": 5.0}, None, np.full(len(StateCol), 5.0)
    monkeypatch.setattr(selector, "_screen", screened)
    decision = selector.choose(None)
    assert decision.source == "brake" and decision.action[0] == -1.0


def test_an_offset_that_holds_the_vehicle_in_place_is_tried_last(monkeypatch):
    def option(name, progress_m, violation=None):
        poses = np.zeros((2, PLAN_COLUMNS))
        poses[-1, PlanCol.X] = progress_m
        return Decision(np.zeros(2), None, None, ExecutionCheck(0, 0, violation, poses), name)

    selector = object.__new__(CommandSelector)
    monkeypatch.setattr(selector, "_alternatives", lambda _wanted: iter([option("held", 0.1), option("moves", 4.0)]))
    monkeypatch.setattr(selector, "_brake", lambda _wanted: option("brake", 0.0))
    escapes = selector._escapes(option("plan", 5.0, "projected_boundary"))
    assert [escape.source for escape in escapes] == ["moves", "held", "brake"]
