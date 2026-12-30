"""SAH-Drive for a whole fleet."""

from pathlib import Path

import numpy as np
import torch

from ..pdm_hybrid.planner import PDMHybridPlanner
from ..pdm_hybrid.selector import CommandSelector
from ..world.fleet import Fleet, SlotPlan
from .forecast import PathForecaster
from .geometry import model_history
from .sampler import CANDIDATES, DDIM_STEPS, DiffusionSampler
from .scorer import surroundings
from .vehicle import REFRESH_TICKS, Record, VehicleSwitch


class SahDrivePlanner:
    """Drives every vehicle with PDM-Hybrid and switches to a sampled path when the scores ask for it."""

    def __init__(
        self,
        hybrid: PDMHybridPlanner,
        weights_path: str | Path,
        seed: int,
        device: str | torch.device = "cpu",
        candidates: int = CANDIDATES,
        ddim_steps: int = DDIM_STEPS,
    ) -> None:
        self.hybrid, self.seed = hybrid, seed
        self.sampler = DiffusionSampler(weights_path, device, candidates, ddim_steps)
        self.vehicles = {}

    def before_tick(self, fleet: Fleet) -> None:
        self.hybrid.before_tick(fleet)
        waiting = []
        for slot in (slot for slot, active in enumerate(fleet.active) if active):
            vehicle = self.vehicles.setdefault(slot, VehicleSwitch((self.seed, slot)))
            vehicle.observe(fleet.kinematics(slot))
            planned = fleet.plans[slot]
            if planned is None or planned.model_input is None or not vehicle.warmed_up:
                continue
            vehicle.surroundings = surroundings(fleet.env, fleet.agents[slot])
            if vehicle.surroundings is not None and fleet.tick % REFRESH_TICKS == 0:
                waiting.append(vehicle)
        if waiting:
            histories = [model_history(vehicle.motion) for vehicle in waiting]
            sampled = self.sampler.sample(histories, [vehicle.noise_key for vehicle in waiting], fleet.tick)
            for vehicle, candidates in zip(waiting, sampled, strict=True):
                vehicle.candidates = candidates

    def choose(self, fleet: Fleet, slot: int, planned: SlotPlan) -> np.ndarray:
        selector = CommandSelector(fleet.env, fleet.agents[slot], planned.plan)
        path = self.hybrid.trajectory(slot, planned)
        baseline = selector.choose(path)
        vehicle = self.vehicles.get(slot)
        if vehicle is None:
            return baseline.action
        if planned.model_input is None or not fleet.active[slot]:
            vehicle.forget()
            return baseline.action
        forecaster = PathForecaster(selector)
        return vehicle.choose(fleet.tick, forecaster, baseline, path)

    def records(self) -> dict[int, list[Record]]:
        """Switch records by slot: every refresh, and every tick a proposed path was driven."""
        return {slot: vehicle.records for slot, vehicle in self.vehicles.items()}
