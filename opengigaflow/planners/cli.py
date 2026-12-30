"""Command line for the PDM-Hybrid and SAH-Drive planners: python -m opengigaflow.planners <command> [options].

    python -m opengigaflow.planners drive --planner pdm_hybrid --map MAP.bin --hybrid-weights OFFSET.ckpt \
        --out runs/hybrid
    python -m opengigaflow.planners drive --planner sah_drive --map MAP.bin --hybrid-weights OFFSET.ckpt \
        --sah-weights SAH.ckpt --out runs/sah
"""

import argparse
import fcntl
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .layout import TICK_S
from .pdm_hybrid.planner import PDMHybridPlanner
from .sah_drive.denoiser import NOISE_LEVELS
from .sah_drive.planner import SahDrivePlanner
from .sah_drive.sampler import CANDIDATES, DDIM_STEPS
from .world.background import BACKGROUND_SHARE
from .world.fleet import LAST_NEW_GOAL_TICK, Fleet
from .world.placement import DENSITIES
from .world.settings import SCENARIO_TICKS


PDM_HYBRID, SAH_DRIVE = "pdm_hybrid", "sah_drive"
MAP_SUFFIX = ".bin"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m opengigaflow.planners", description="Drive scenes with the PDM-Hybrid and SAH-Drive planners."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    drive = commands.add_parser("drive", help="drive one scene and write its states, events and summary")
    drive.add_argument(
        "--planner",
        choices=(PDM_HYBRID, SAH_DRIVE),
        required=True,
        help="drives every judged vehicle; background, unplaced and finished ones follow the native PDM-Closed plan",
    )
    drive.add_argument("--map", type=Path, required=True, help="map .bin file")
    drive.add_argument(
        "--hybrid-weights",
        type=Path,
        required=True,
        help="released pdm_offset_checkpoint.ckpt, or a JSON manifest of fine-tuned PDM-Offset weights",
    )
    drive.add_argument("--sah-weights", type=Path, help="SAH-Drive diffusion checkpoint (.ckpt), for sah_drive")
    drive.add_argument("--agents", type=int, default=24, help="vehicles in the scene (default: %(default)s)")
    drive.add_argument(
        "--ticks",
        type=int,
        default=120,
        help=f"{TICK_S} s ticks to drive, at most {SCENARIO_TICKS} (one engine episode); goals reached from tick "
        f"{LAST_NEW_GOAL_TICK} on are not replaced (default: %(default)s)",
    )
    drive.add_argument("--seed", type=int, default=0, help="scene and sampling seed (default: %(default)s)")
    drive.add_argument(
        "--density",
        choices=tuple(DENSITIES),
        default="flow",
        help="spacing of the starting vehicles (default: %(default)s)",
    )
    drive.add_argument(
        "--background-share",
        type=float,
        default=BACKGROUND_SHARE,
        help="share of the placed vehicles that become background traffic, from 0 to below 1 (default: %(default)s)",
    )
    drive.add_argument("--device", default="cpu", help="torch device of the SAH-Drive sampler (default: %(default)s)")
    drive.add_argument(
        "--sah-candidates",
        type=int,
        default=CANDIDATES,
        help="paths the SAH-Drive sampler proposes per vehicle and refresh (default: %(default)s)",
    )
    drive.add_argument(
        "--sah-ddim-steps",
        type=int,
        default=DDIM_STEPS,
        help=f"denoising steps of the SAH-Drive sampler, 1 to {NOISE_LEVELS} (default: %(default)s)",
    )
    drive.add_argument("--out", type=Path, required=True, help="new or empty output folder")
    return parser


def check_drive_args(args: argparse.Namespace) -> None:
    if args.agents < 1 or args.ticks < 1:
        raise SystemExit("--agents and --ticks must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must not be negative")
    if not 0.0 <= args.background_share < 1.0:
        raise SystemExit("--background-share must be at least 0 and below 1")
    if args.sah_candidates < 1 or not 1 <= args.sah_ddim_steps <= NOISE_LEVELS:
        raise SystemExit(f"--sah-candidates must be positive and --sah-ddim-steps between 1 and {NOISE_LEVELS}")
    check_out(args.out)
    if args.ticks > SCENARIO_TICKS:
        raise SystemExit(f"--ticks must be at most {SCENARIO_TICKS}")
    for path in (args.map, args.hybrid_weights):
        if not path.is_file():
            raise SystemExit(f"not a file: {path}")
    if args.map.suffix != MAP_SUFFIX:
        raise SystemExit(f"--map must be a {MAP_SUFFIX} file: {args.map}")
    if args.planner == SAH_DRIVE and (args.sah_weights is None or not args.sah_weights.is_file()):
        raise SystemExit("sah_drive needs --sah-weights pointing to the diffusion checkpoint")
    check_device(args.device)


def check_out(out: Path) -> None:
    try:
        if out.exists() and not out.is_dir():
            raise SystemExit(f"--out must be a folder: {out}")
        if out.is_dir():
            check_empty(out)
    except OSError as error:
        raise SystemExit(f"cannot use --out {out}: {error.strerror}") from error


def check_device(name: str) -> None:
    try:
        torch.zeros(1, device=name).cpu()
    except (RuntimeError, AssertionError) as error:  # AssertionError: this torch build has no such backend
        raise SystemExit(f"--device {name} cannot be used: {str(error).splitlines()[0]}") from error


def make_planner(args: argparse.Namespace) -> PDMHybridPlanner | SahDrivePlanner:
    try:
        hybrid = PDMHybridPlanner(args.hybrid_weights)
        if args.planner == PDM_HYBRID:
            return hybrid
        return SahDrivePlanner(hybrid, args.sah_weights, args.seed, **sampling_options(args))
    except (ValueError, OSError) as error:  # not the released checkpoint, a broken manifest or an unreadable file
        raise SystemExit(f"cannot load the weights: {error}") from error


def sampling_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"device": args.device, "candidates": args.sah_candidates, "ddim_steps": args.sah_ddim_steps}


def make_fleet(args: argparse.Namespace) -> Fleet:
    try:
        return Fleet(str(args.map), args.agents, args.seed, args.density, args.background_share)
    except (ValueError, RuntimeError, MemoryError) as error:  # too many vehicles, or a map file the engine refuses
        raise SystemExit(f"cannot build the scene: {error}") from error


def drive(args: argparse.Namespace) -> None:
    check_drive_args(args)
    started = time.time()
    planner = make_planner(args)
    with closing(make_fleet(args)) as fleet, claimed(args.out):
        states, events = [fleet.states()], {}
        for tick in range(1, args.ticks + 1):
            happened = fleet.step(planner)
            states.append(fleet.states())
            if happened:
                events[tick] = happened
        summary = {
            "planner": args.planner,
            "map": str(args.map),
            "agents": args.agents,
            "ticks": args.ticks,
            "seed": args.seed,
            "density": args.density,
            "background_share": args.background_share,
            "placement": fleet.placement_counts,
            "background_slots": sorted(fleet.background.drivers),
            "unplaced_slots": fleet.unplaced_slots,
            "seconds": round(time.time() - started, 1),
        }
        records = None
        if isinstance(planner, SahDrivePlanner):
            summary["sampling"] = sampling_options(args)
            records = planner.records()
        write_run(args.out, np.stack(states), events, records, summary)
    print(json.dumps(summary))


@contextmanager
def claimed(out: Path) -> Iterator[None]:
    """Hold out for this run. The lock ends with the process, so a run that was killed leaves the folder free."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        folder = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise SystemExit(f"cannot use --out {out}: {error.strerror}") from error
    try:
        try:
            fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"--out is used by another run: {out}") from error
        check_empty(out)
        yield
    finally:
        os.close(folder)


def check_empty(out: Path) -> None:
    if any(out.iterdir()):
        raise SystemExit(f"--out must be a new or empty folder, so no file of another run is mixed in: {out}")


def write_run(
    folder: Path, states: np.ndarray, events: dict[int, dict], records: dict[int, list] | None, summary: dict[str, Any]
) -> None:
    np.save(folder / "states.npy", states)
    write_json(folder / "events.json", events)
    if records is not None:
        write_json(folder / "switch_records.json", records)
    write_json(folder / "summary.json", summary)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, default=plain) + "\n")


def plain(value: Any) -> Any:
    """JSON form of numpy scalars, arrays and dataclass records."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    raise TypeError(f"cannot write {type(value).__name__} as JSON")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "drive":
        drive(args)
