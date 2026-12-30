"""SAH-Drive state and decision of one vehicle."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from ..layout import Kinematics
from ..pdm_hybrid.features import HISTORY_FRAMES
from ..pdm_hybrid.selector import Decision
from ..tracking.tracker import Tracking, to_local
from .forecast import PathForecaster
from .geometry import aged_path, blend_paths, drivable_paths, rear_axle_motion
from .scorer import LIGHT_CLEAR, OFF_ROUTE
from .switch import Switch, proposal_share


REFRESH_TICKS = 5  # new candidates every 0.5 s
WARMUP_TICKS = HISTORY_FRAMES  # the PDM-Hybrid path is first corrected with this much history
MIN_SHARE, FULL_SHARE = 0.01, 0.99


@dataclass(frozen=True)
class ScoredCandidate:
    index: int
    path: np.ndarray
    points: float
    drivable: bool


@dataclass(frozen=True)
class Proposal:
    """The best path of the last refresh."""

    tick: int
    path: np.ndarray
    candidate: int
    points: float
    hybrid_points: float


@dataclass
class Record:
    """What the switch did at one tick."""

    tick: int
    status: str = "warmup"
    leads: int | None = None
    light: int | None = None
    hybrid_points: float | None = None
    proposal_points: float | None = None
    drivable_points: float | None = None
    best_candidate: int | None = None
    scored: int | None = None
    left_route: int = 0
    rejected: int = 0
    poor_refreshes: int | None = None
    hybrid_weight: float | None = None
    proposal_weight: float | None = None
    use_proposals: bool | None = None
    proposal_candidate: int | None = None  # candidate of the kept proposal; it was driven only if driven_share > 0
    share: float | None = None
    driven_share: float = 0.0


@dataclass
class VehicleSwitch:
    noise_key: tuple[int, int]  # (scene seed, slot)
    motion: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=WARMUP_TICKS))
    yaw_rate_radps: float = 0.0
    switch: Switch = field(default_factory=Switch)
    proposal: Proposal | None = None
    surroundings: tuple[int, int] | None = None  # (vehicles ahead, governing light)
    candidates: np.ndarray | None = None
    records: list[Record] = field(default_factory=list)

    def observe(self, kinematics: Kinematics) -> None:
        yaw_rate = kinematics["yaw_rate_radps"]
        previous = self.yaw_rate_radps if self.motion else yaw_rate
        self.motion.append(rear_axle_motion(kinematics, previous))
        self.yaw_rate_radps = yaw_rate
        self.surroundings = self.candidates = None

    @property
    def warmed_up(self) -> bool:
        return len(self.motion) == WARMUP_TICKS

    def forget(self) -> None:
        self.switch, self.proposal = Switch(), None

    def choose(self, tick: int, forecaster: PathForecaster, baseline: Decision, hybrid_path: np.ndarray) -> np.ndarray:
        """Command for this tick. baseline is the finished PDM-Hybrid decision and is returned whenever in doubt."""
        record = Record(tick)
        action = self._choose(record, forecaster, baseline, hybrid_path)
        if tick % REFRESH_TICKS == 0 or record.driven_share > 0:
            self.records.append(record)
        return action

    def _choose(
        self, record: Record, forecaster: PathForecaster, baseline: Decision, hybrid_path: np.ndarray
    ) -> np.ndarray:
        if not self.warmed_up:
            return baseline.action
        if self.surroundings is None:
            self.switch.release()
            self.proposal = None
            record.status = "unknown"
            return baseline.action
        record.status, record.share = "closed", 0.0
        record.leads, record.light = self.surroundings
        hybrid_path = to_local(hybrid_path, forecaster.selector.origin)
        if record.tick % REFRESH_TICKS == 0:
            self.proposal = None
            self._refresh(record, forecaster, baseline, hybrid_path)
        record.use_proposals = self.switch.use_proposals
        if not self.switch.use_proposals or self.proposal is None:
            return baseline.action
        return self._drive_proposal(self.proposal, record, forecaster, baseline, hybrid_path)

    def _refresh(self, record: Record, forecaster: PathForecaster, baseline: Decision, hybrid_path: np.ndarray) -> None:
        """Score both planners over 4 s, update the switch and keep the best path that can be driven."""
        hybrid_points = None
        if baseline.reference is not None:
            hybrid = Tracking(baseline.action, baseline.reference, baseline.stop_brake_tick)
            hybrid_points, _ = forecaster.points(hybrid)
        if hybrid_points is None:
            self.switch.use_proposals = False
            record.status = "hybrid_unknown"
            return
        scored = list(self._scored_candidates(record, forecaster, hybrid_path))
        best_points = max((candidate.points for candidate in scored), default=0.0)
        drivable = (candidate for candidate in scored if candidate.drivable)
        best = max(drivable, key=lambda candidate: candidate.points, default=None)
        self.switch.update(hybrid_points, best_points, record.leads, record.light != LIGHT_CLEAR)
        if best is not None:
            self.proposal = Proposal(record.tick, best.path, best.index, best.points, hybrid_points)
            record.drivable_points, record.best_candidate = best.points, best.index
        record.hybrid_points, record.scored = hybrid_points, len(scored)
        record.proposal_points = best_points if scored else None
        record.poor_refreshes = self.switch.poor_refreshes
        record.hybrid_weight, record.proposal_weight = self.switch.hybrid_weight, self.switch.proposal_weight
        if self.switch.use_proposals and best is None:
            record.status = "no_drivable_path"

    def _scored_candidates(
        self, record: Record, forecaster: PathForecaster, hybrid_path: np.ndarray
    ) -> Iterator[ScoredCandidate]:
        """Every candidate that can be judged and stays on the route."""
        assert self.candidates is not None  # the planner samples before every refresh
        for index, path in enumerate(drivable_paths(self.candidates, forecaster.kinematics, hybrid_path)):
            flags, points, drivable = self._judge(forecaster, path)
            record.left_route += bool(flags & OFF_ROUTE)
            record.rejected += bool(flags and not flags & OFF_ROUTE)
            if points is not None:
                yield ScoredCandidate(index, path, points, drivable)

    @staticmethod
    def _judge(forecaster: PathForecaster, path: np.ndarray) -> tuple[int, float | None, bool]:
        """(violations, points, drivable). points is None for a path that is not worth driving."""
        flags = forecaster.shape_violations(path)
        near = None if flags else forecaster.near(path)
        if near is None:
            return flags, None, False
        points, score = forecaster.points(near.tracking)
        if score is None:
            return 0, None, False
        return score.flags, None if score.flags & OFF_ROUTE else points, near.clear

    def _drive_proposal(
        self,
        proposal: Proposal,
        record: Record,
        forecaster: PathForecaster,
        baseline: Decision,
        hybrid_path: np.ndarray,
    ) -> np.ndarray:
        record.proposal_candidate = proposal.candidate
        share = proposal_share(proposal.points, proposal.hybrid_points)
        if share < MIN_SHARE:
            record.status = "hybrid_better"
            return baseline.action
        path = aged_path(proposal.path, record.tick - proposal.tick, hybrid_path)
        axle_m = forecaster.kinematics["rear_axle_to_center_m"]
        for weight in (share, 1.0) if share < FULL_SHARE else (1.0,):
            near = forecaster.near(blend_paths(hybrid_path, path, weight, axle_m))
            if near is not None and near.clear:
                record.status, record.share, record.driven_share = "accepted", weight, weight
                return near.tracking.action
        record.status = "blend_unknown" if near is None else "blend_rejected"
        return baseline.action
