"""PDM-Hybrid for a whole fleet."""

from pathlib import Path

import numpy as np
import torch

from ..world.fleet import Fleet, SlotPlan
from .fusion import fuse
from .model import load_offset_model
from .poses import from_frame
from .selector import CommandSelector


class PDMHybridPlanner:
    def __init__(self, weights_path: str | Path) -> None:
        self.model = load_offset_model(weights_path)
        self.learned = {}

    def before_tick(self, fleet: Fleet) -> None:
        """Correct the paths of all vehicles that have model inputs, in one batch."""
        inputs = {
            slot: planned.model_input.features
            for slot, planned in enumerate(fleet.plans)
            if planned is not None and planned.model_input is not None
        }
        self.learned = {}
        if not inputs:
            return
        rows = list(inputs.values())
        batch = {name: torch.as_tensor(np.stack([row[name] for row in rows])) for name in rows[0]}
        with torch.no_grad():
            self.learned = dict(zip(inputs, self.model(batch).numpy(), strict=True))

    def trajectory(self, slot: int, planned: SlotPlan) -> np.ndarray | None:
        """World-frame path to drive: fused with the learned poses when available, None without a valid plan."""
        if not planned.plan["valid"]:
            return None
        native = np.asarray(planned.plan["trajectory"], np.float64)
        model_input = planned.model_input
        if model_input is None:
            return native
        learned_rear = from_frame(model_input.rear_axle_pose, self.learned[slot])
        return fuse(native, learned_rear, model_input.rear_axle_to_center_m)

    def choose(self, fleet: Fleet, slot: int, planned: SlotPlan) -> np.ndarray:
        selector = CommandSelector(fleet.env, fleet.agents[slot], planned.plan)
        return selector.choose(self.trajectory(slot, planned)).action
