"""The engine as the planners use it: one world with readable vehicle states, own routes and PDM-Closed plans."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from opengigaflow.ocean.drive.drive import Drive

from ..layout import PLAN_HORIZON_S, XY, Kinematics, NativePlan
from . import binding
from .library import address, native_library


STATE_TOLERANCE_M = 1e-3
SAME_STATE_KEYS = ("x", "y", "length", "width")


class PlannerDrive(Drive):
    """Drive without any change to the engine: everything the planners add lives in their own extension."""

    def __init__(self, **settings: Any) -> None:
        self.world = None
        super().__init__(**settings)

    def _create_env_batch(self) -> None:
        self._close_world()
        super()._create_env_batch()
        try:
            self.world = binding.create_world(self.c_envs, self.dt, self.num_agents)
        except (ValueError, RuntimeError):
            super().close()
            raise

    def _close_world(self) -> None:
        if self.world is not None:
            binding.destroy_world(self.world)
            self.world = None

    def close(self) -> None:
        self._close_world()
        super().close()

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, list]:
        result = super().reset(seed)
        native_library().forget_vehicles(self.world)
        self._check_state_layout()
        return result

    def step(self, actions: np.ndarray) -> tuple:
        commands = np.array(actions, np.float32).reshape(self.actions.shape)
        native_library().hold_standing_vehicles(self.world, address(commands))
        result = super().step(commands)
        native_library().update_after_step(self.world)
        return result

    def set_agent_states(self, idx: Sequence[int], *state: Any, **options: Any) -> None:
        super().set_agent_states(idx, *state, **options)
        agents = np.ascontiguousarray(idx, np.int32)
        native_library().update_after_placement(self.world, len(agents), address(agents))

    def set_agent_route(self, agent_idx: int, lane_indices: Sequence[int]) -> None:
        """Replace the route by map lanes in travel order, each an exit of the lane before it.

        At the start of an episode the goals move onto the new route, unless it is too short for them.
        """
        lanes = np.asarray(lane_indices)
        route = np.ascontiguousarray(lanes, np.int32) if lanes.dtype.kind in "iu" and lanes.ndim == 1 else None
        if (
            route is None
            or not np.array_equal(route, lanes)
            or not native_library().install_agent_route(self.world, agent_idx, len(route), address(route))
        ):
            raise ValueError(
                f"Agent {agent_idx} needs a route of 1 to {binding.MAX_ROUTE_LENGTH} connected drivable lanes"
            )

    def get_agent_kinematics(self, agent_idx: int) -> Kinematics:
        return binding.get_agent_kinematics(self.world, agent_idx)

    def get_agent_goal_state(self, agent_idx: int) -> dict[str, Any]:
        return binding.get_agent_goal_state(self.world, agent_idx)

    def get_pdm_plan(
        self,
        agent_idx: int,
        horizon_s: float = PLAN_HORIZON_S,
        yellow_decisions: dict | None = None,
        lateral_idx: int = binding.PDM_QUERY_ANY_LATERAL,
    ) -> NativePlan:
        """PDM-Closed plan and the state it starts from. The vehicle's stop-or-go memory is updated in place."""
        decisions = {} if yellow_decisions is None else yellow_decisions
        plan = binding.get_pdm_plan(self.world, agent_idx, horizon_s, decisions, lateral_idx)
        return {**self.get_agent_kinematics(agent_idx), **plan}

    def _check_state_layout(self) -> None:
        """Both extensions compile the same engine headers. A stale build of one of them reads wrong values."""
        engine = self.get_global_agent_state()
        expected = np.column_stack([engine[key] for key in SAME_STATE_KEYS])
        states = [self.get_agent_kinematics(int(agent)) for agent in self.get_state()[0]["active_agent_indices"]]
        seen = [[*state["center_world_xyz"][XY], state["length_m"], state["width_m"]] for state in states]
        if not np.allclose(seen, expected, rtol=0.0, atol=STATE_TOLERANCE_M):
            raise RuntimeError("The planner and engine extensions do not match: build them again")
