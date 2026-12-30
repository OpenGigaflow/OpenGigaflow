"""PDM-Hybrid and SAH-Drive drive a public CARLA map. Untrained stand-in weights keep the test free of downloads."""

import json

import numpy as np
import pytest

from opengigaflow.planners import cli
from opengigaflow.planners.layout import StateCol
from opengigaflow.planners.native.queries import infraction_flags
from opengigaflow.planners.pdm_hybrid import planner as hybrid_planner
from opengigaflow.planners.sah_drive import sampler as sah_sampler
from opengigaflow.planners.sah_drive.geometry import MotionCol
from opengigaflow.planners.sah_drive.planner import SahDrivePlanner
from opengigaflow.planners.world.fleet import STATE_FIELDS, Fleet
from opengigaflow.planners.world.placement import PlacementError
from planner_helpers import TOWN02, TOWN03, random_denoiser_weights, zero_offset_model


AGENTS, TICKS = 8, 25


@pytest.fixture
def stand_in_weights(monkeypatch):
    monkeypatch.setattr(hybrid_planner, "load_offset_model", zero_offset_model)
    monkeypatch.setattr(sah_sampler, "load_lightning_weights", random_denoiser_weights)


def drive(planner_name, seed):
    planner = hybrid_planner.PDMHybridPlanner("unused")
    if planner_name == "sah_drive":
        planner = SahDrivePlanner(planner, "unused", seed)
    fleet = Fleet(TOWN03, AGENTS, seed, "flow")
    try:
        states = [fleet.states()]
        for _ in range(TICKS):
            fleet.step(planner)
            states.append(fleet.states())
    finally:
        fleet.close()
    return np.stack(states)


@pytest.mark.parametrize("planner_name", ["pdm_hybrid", "sah_drive"])
def test_planner_drives_and_repeats_exactly(stand_in_weights, planner_name):
    first = drive(planner_name, seed=3)
    assert first.shape[:2] == (TICKS + 1, AGENTS)
    assert np.isfinite(first).all()
    speeds = first[-1, :, StateCol.SPEED]
    assert (np.abs(speeds) > 0.5).any(), "nobody moved"
    np.testing.assert_array_equal(first, drive(planner_name, seed=3))


def test_the_networks_see_how_the_vehicles_move(stand_in_weights, monkeypatch):
    planner = SahDrivePlanner(hybrid_planner.PDMHybridPlanner("unused"), "unused", seed=3)
    sample, histories = planner.sampler.sample, []
    monkeypatch.setattr(
        planner.sampler, "sample", lambda motion, *rest: histories.extend(motion) or sample(motion, *rest)
    )
    fleet = Fleet(TOWN03, AGENTS, 3, "flow", background_share=0.0)
    try:
        for _ in range(TICKS + 1):
            fleet.step(planner)
        inputs = [
            (slot, planned.model_input) for slot, planned in enumerate(fleet.plans) if planned and planned.model_input
        ]
        speeds = [fleet.kinematics(slot)["speed_signed_mps"] for slot, _ in inputs]
        np.testing.assert_allclose([seen.features["ego_velocity"][-1, 0] for _, seen in inputs], speeds, atol=1e-3)
        assert max(speeds) > 1.0
        assert histories and min(motion[0, MotionCol.X] for motion in histories) < -1.0
    finally:
        fleet.close()


def drive_args(tmp_path, *extra, planner="pdm_hybrid"):
    """Parsed arguments of a valid run; later options replace earlier ones."""
    files = ["--map", TOWN03, "--hybrid-weights", TOWN03, "--sah-weights", TOWN03, "--out", str(tmp_path / "new")]
    return cli.build_parser().parse_args(["drive", "--planner", planner, *files, *extra])


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--map", "none.bin", "not a file"),
        ("--map", __file__, "must be a .bin file"),
        ("--sah-weights", "none.ckpt", "sah-weights"),
        ("--seed", "-1", "seed"),
        ("--agents", "0", "positive"),
        ("--ticks", "601", "at most 600"),
        ("--background-share", "1", "background-share"),
        ("--sah-candidates", "0", "sah-candidates"),
        ("--sah-ddim-steps", "101", "sah-ddim-steps"),
        ("--device", "no-such-device", "no-such-device cannot be used"),
        ("--device", "meta", "meta cannot be used"),
        ("--out", TOWN03, "must be a folder"),
    ],
)
def test_cli_rejects_a_bad_option(tmp_path, option, value, message):
    cli.check_drive_args(drive_args(tmp_path, planner="sah_drive"))
    with pytest.raises(SystemExit, match=message):
        cli.check_drive_args(drive_args(tmp_path, option, value, planner="sah_drive"))


def test_cli_reports_unusable_files_without_a_traceback(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="cannot load the weights"):
        cli.make_planner(drive_args(tmp_path))
    monkeypatch.setattr(hybrid_planner, "load_offset_model", lambda path: open(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="cannot load the weights"):
        cli.make_planner(drive_args(tmp_path))
    broken = tmp_path / "broken.bin"
    broken.write_bytes(b"not a map")
    with pytest.raises(SystemExit, match="cannot build the scene"):
        cli.make_fleet(drive_args(tmp_path, "--map", str(broken)))


@pytest.mark.parametrize("planner_name", ["pdm_hybrid", "sah_drive"])
def test_cli_writes_one_run(stand_in_weights, tmp_path, planner_name):
    out = tmp_path / "run"
    files = ["--map", TOWN03, "--hybrid-weights", TOWN03, "--sah-weights", TOWN03, "--out", str(out)]
    scene = [
        "--agents",
        "4",
        "--ticks",
        "22",
        "--background-share",
        "0",
        "--sah-candidates",
        "4",
        "--sah-ddim-steps",
        "2",
    ]
    cli.main(["drive", "--planner", planner_name, *files, *scene])
    assert np.load(out / "states.npy").shape == (23, 4, len(STATE_FIELDS))
    summary = json.loads((out / "summary.json").read_text())
    assert summary["background_share"] == 0 and summary["background_slots"] == []
    assert isinstance(json.loads((out / "events.json").read_text()), dict)
    assert (out / "switch_records.json").exists() == (planner_name == "sah_drive")
    assert ("sampling" in summary) == (planner_name == "sah_drive")


def test_cli_rejects_a_used_output_folder(tmp_path):
    (tmp_path / "switch_records.json").write_text("{}")
    with pytest.raises(SystemExit, match="new or empty folder"):
        cli.check_drive_args(drive_args(tmp_path, "--out", str(tmp_path)))


def test_an_output_folder_is_claimed_once(tmp_path):
    out = tmp_path / "run"
    with cli.claimed(out), pytest.raises(SystemExit, match="another run"), cli.claimed(out):
        pass
    with cli.claimed(out):  # the lock ends with the run, also when its process is killed
        pass
    (out / "states.npy").write_bytes(b"")
    with pytest.raises(SystemExit, match="new or empty"), cli.claimed(out):
        pass
    assert [path.name for path in out.iterdir()] == ["states.npy"]


def test_an_output_folder_that_cannot_be_made_is_reported(tmp_path):
    (tmp_path / "file").write_text("")
    (tmp_path / "link").symlink_to(tmp_path / "nowhere")
    for folder in (tmp_path / "file" / "run", tmp_path / "link"):
        with pytest.raises(SystemExit, match="cannot use --out"), cli.claimed(folder):
            pass


def test_an_empty_folder_keeps_its_mode_and_links(tmp_path):
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with cli.claimed(link):
        pass
    assert link.is_symlink() and (target.stat().st_mode & 0o777) == 0o700


def test_background_share_sets_how_many_vehicles_are_not_judged():
    for share, expected in ((0.0, 0), (0.5, 4)):
        fleet = Fleet(TOWN03, AGENTS, 0, "flow", background_share=share)
        try:
            assert not fleet.unplaced_slots
            assert len(fleet.background.drivers) == expected
            assert int(fleet.active.sum()) == AGENTS - expected
        finally:
            fleet.close()


def test_scene_refuses_vehicles_placed_on_unplaced_spawns():
    # Town02 has no room for 24 vehicles at flow spacing; with seed 1 placed vehicles land on unplaced ones
    with pytest.raises(PlacementError, match="found no place"):
        Fleet(TOWN02, 24, 1, "flow")


def test_scene_keeps_unplaced_vehicles_that_touch_nobody():
    # with seed 133 some vehicles find no place, and no placed vehicle touches them
    fleet = Fleet(TOWN02, 24, 133, "flow")
    try:
        assert fleet.unplaced_slots
    finally:
        fleet.close()


def test_scene_starts_clear_of_unplaced_vehicles(stand_in_weights):
    # with seed 12 seven vehicles stay at their spawn; a placed one used to drive into one of them on tick 2
    planner = hybrid_planner.PDMHybridPlanner("unused")
    fleet = Fleet(TOWN02, 24, 12, "flow")
    try:
        assert fleet.placement_counts["stopped_for_unplaced"] > 0
        for _ in range(10):
            fleet.step(planner)
            assert not any(infraction_flags(fleet.kinematics(slot))[0] for slot in range(24))
    finally:
        fleet.close()


def test_every_vehicle_is_judged_or_reported():
    fleet = Fleet(TOWN03, 24, 1018, "flow")  # two routes of this scene cross their own start
    try:
        unjudged = {slot for slot, judge in enumerate(fleet.judges) if judge is None}
        assert unjudged == {*fleet.background.drivers, *fleet.unplaced_slots}
    finally:
        fleet.close()
