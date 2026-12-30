"""Dual-timescale switch of SAH-Drive: decides which planner should drive. Points run from 0 to 100."""

import math
from dataclasses import dataclass

import numpy as np


GOOD_POINTS = 85.0
REWARD, PENALTY, TIME_CONSTANT = 1.0, 0.5, 2.0
ACCEPTABLE_POINTS, POOR_POINTS, EASY_POINTS = 73.0, 80.0, 93.0
MAX_LEADS = 3
TRAPPED_REFRESHES, CALM_REFRESHES = 5, 6
SATURATED, EMPTY = 0.99, 0.01
SHARE_GAIN_PER_POINT = 5.0


def updated_weight(weight: float, points: float) -> float:
    """Slow memory of how well one planner has been scoring, kept in [0, 1]."""
    if points == GOOD_POINTS:
        return weight
    change = REWARD if points > GOOD_POINTS else -PENALTY
    decay = float(np.exp(-abs(1 / (points - GOOD_POINTS)) / TIME_CONSTANT))
    return min(1.0, max(0.0, weight + change * decay))


@dataclass
class Switch:
    hybrid_weight: float = 0.5
    proposal_weight: float = 0.5
    poor_refreshes: int = 0
    calm_refreshes: int = 0
    use_proposals: bool = False

    def update(self, hybrid_points: float, proposal_points: float, leads: int, light_not_green: bool) -> None:
        """One refresh. The second rule returns to PDM-Hybrid and wins over the first."""
        poor = hybrid_points < POOR_POINTS and proposal_points < POOR_POINTS
        self.poor_refreshes = self.poor_refreshes + 1 if poor else 0
        self.hybrid_weight = updated_weight(self.hybrid_weight, hybrid_points)
        self.proposal_weight = updated_weight(self.proposal_weight, proposal_points)
        hybrid_bad = hybrid_points < ACCEPTABLE_POINTS
        if (self._prefers_proposals(hybrid_points, proposal_points) or hybrid_bad) and leads <= MAX_LEADS:
            self.use_proposals, self.calm_refreshes = True, 0
        if self.poor_refreshes >= TRAPPED_REFRESHES:
            self.use_proposals, self.calm_refreshes = True, 0
        calm = self.calm_refreshes >= CALM_REFRESHES
        if self._prefers_hybrid(hybrid_points, proposal_points) or calm or light_not_green:
            self.use_proposals = hybrid_bad
            self.calm_refreshes = 0 if hybrid_bad else self.calm_refreshes
        self.calm_refreshes = self.calm_refreshes + 1 if hybrid_points > EASY_POINTS else 0

    def release(self) -> None:
        """Hand the vehicle back to PDM-Hybrid without forgetting the weights."""
        self.use_proposals, self.poor_refreshes = False, 0

    def _prefers_proposals(self, hybrid_points: float, proposal_points: float) -> bool:
        both = hybrid_points > ACCEPTABLE_POINTS and proposal_points > ACCEPTABLE_POINTS
        higher = max(self.proposal_weight, self.hybrid_weight)
        return both and (self.proposal_weight > self.hybrid_weight or higher < EMPTY)

    def _prefers_hybrid(self, hybrid_points: float, proposal_points: float) -> bool:
        if hybrid_points > ACCEPTABLE_POINTS and proposal_points < ACCEPTABLE_POINTS:
            return True
        both = hybrid_points > ACCEPTABLE_POINTS and proposal_points > ACCEPTABLE_POINTS
        lower = min(self.proposal_weight, self.hybrid_weight)
        return both and (self.hybrid_weight > self.proposal_weight or lower > SATURATED)


def proposal_share(proposal_points: float, hybrid_points: float) -> float:
    """Blend weight of the proposed path: a steep sigmoid of the point difference."""
    ratio = math.exp(-abs(SHARE_GAIN_PER_POINT * (proposal_points - hybrid_points)))
    return 1 / (1 + ratio) if proposal_points >= hybrid_points else ratio / (1 + ratio)
