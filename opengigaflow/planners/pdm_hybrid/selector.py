"""Turn a plan into the command that is really driven, and change it when the forecast hits something."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..layout import NativePlan, StateCol
from ..native.drive import PlannerDrive
from ..native.execution import (
    CHECK_REFERENCE_ROWS,
    ExecutionCheck,
    check_execution,
    lateral_alternatives,
    project_reference,
)
from ..native.queries import actuation_limits, physical_state, standstill_deadband
from ..native.stop_line import enforce_stop
from ..tracking.tracker import Tracking, to_local, track_path


HELD_M = 0.5  # a forecast that ends closer than this leaves the vehicle in place
CREEP_MPS = 0.05  # a slower vehicle without a plan is held instead of braked


@dataclass(frozen=True)
class Decision:
    """A command with its native forecast. reference None means the vehicle brakes without a path."""

    action: np.ndarray
    reference: np.ndarray | None
    stop_brake_tick: int | None
    check: ExecutionCheck
    source: str = "plan"


class CommandSelector:
    """Selects one vehicle's command for one tick."""

    def __init__(self, env: PlannerDrive, agent: int, plan: NativePlan) -> None:
        self.env, self.agent, self.plan = env, agent, plan
        self.state = physical_state(plan)
        self.limits = actuation_limits(plan)
        self.origin = plan["world_origin_xy_m"]
        self.native = to_local(plan["trajectory"], self.origin) if plan["valid"] else None

    def track(self, path: np.ndarray, speed_cap_plan: np.ndarray | None) -> Tracking:
        return track_path(
            *(self.state, path, self.plan["wheelbase_m"], self.limits),
            speed_cap_plan=speed_cap_plan,
            standstill_deadband_mps3=standstill_deadband(self.env),
        )

    def choose(self, trajectory: np.ndarray | None) -> Decision:
        """trajectory is the world-frame path to drive, or None to brake because no valid plan exists."""
        if trajectory is None:
            action = np.array([-1.0 if self.plan["speed_signed_mps"] > CREEP_MPS else 0.0, 0.0], np.float32)
            wanted = self._screen(action, None)
        else:
            tracking = self.track(to_local(trajectory, self.origin), self.native)
            wanted = self._screen(tracking.action, tracking)
        if wanted.check.violation in (None, "inactive"):
            return wanted
        best = None
        for option in self._escapes(wanted):
            if option.check.violation is None:
                return option
            if best is None or _lasts_longer(option, best):
                best = option
        assert best is not None  # braking is always an option
        return best  # every option is hit: keep the one that leaves the most time

    def _screen(self, action: np.ndarray, tracking: Tracking | None, *, source: str = "plan") -> Decision:
        """Apply the stop-line rule, then forecast the command. A forced stop is followed by the native path."""
        action = np.clip(action, -1.0, 1.0)
        action, stop_reason = enforce_stop(self.env, self.agent, self.plan, action, tracking, self.native)
        reference = tracking.reference if tracking else None
        brake_tick = tracking.stop_brake_tick if tracking else None
        if stop_reason is not None or source == "brake":
            reference, brake_tick = self.native, 1
        check = check_execution(self.env, self.agent, action, reference, brake_tick)
        return Decision(action, reference, brake_tick, check, source)

    def _escapes(self, wanted: Decision) -> Iterator[Decision]:
        """Steer first when the road edge is the threat, brake first when another vehicle is."""
        if wanted.check.violation == "projected_boundary":
            # an offset that holds the vehicle in place comes last, or it would block the road for good
            yield from sorted(self._alternatives(wanted), key=lambda option: option.check.progress_m < HELD_M)
            yield self._brake(wanted)
        else:
            yield self._brake(wanted)
            yield from self._alternatives(wanted)

    def _brake(self, wanted: Decision) -> Decision:
        moving = self.state[StateCol.SPEED] > 0.0 or self.state[StateCol.ACCEL_LONG] > 0.0
        action = np.array([-1.0 if moving else 0.0, wanted.action[1]], np.float32)
        if self.native is not None:
            reference = self.native[:CHECK_REFERENCE_ROWS]
            forecast = project_reference(self.env, self.agent, self.state, reference, stop_brake_tick=1)
            if forecast is not None:
                action = forecast[1][0]
        return self._screen(action, None, source="brake")

    def _alternatives(self, wanted: Decision) -> Iterator[Decision]:
        lateral_proposal = self.plan.get("_lateral_proposal")
        if lateral_proposal is None or not wanted.check.known:
            return
        for offset in lateral_alternatives(self.plan["candidate_idx"]):
            alternative = lateral_proposal(offset)
            if alternative["valid"]:
                path = to_local(alternative["trajectory"], self.origin)
                tracking = self.track(path, path)
                yield self._screen(tracking.action, tracking, source="alternative")


def _lasts_longer(option: Decision, best: Decision) -> bool:
    ticks, best_ticks = option.check.first_impact_tick, best.check.first_impact_tick
    return ticks > best_ticks or (ticks == best_ticks and option.source == "brake")
