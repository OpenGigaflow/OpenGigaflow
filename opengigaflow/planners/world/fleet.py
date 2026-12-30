"""One closed-loop scene: one planner drives the vehicles, a share of them is background traffic."""

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..layout import TICK_S, XY, Kinematics, NativePlan
from ..native.drive import PlannerDrive
from ..native.queries import infraction_flags, is_driving
from ..native.stop_line import query_plan
from ..pdm_hybrid.features import CENTERLINE_POINTS, HISTORY_FRAMES, HistoryFrame, ModelInput, build_model_input
from .background import BACKGROUND_SHARE, BackgroundDrivers
from .judge import GOAL, GOAL_ALONG_M, GOAL_RADIUS_M, MAX_ROUTE_LANES, SlotJudge, native_task
from .placement import Gathering
from .randomness import ROLES, scene_rng
from .settings import scene_settings


LAST_NEW_GOAL_TICK = 480  # a goal reached from this tick on is not replaced: too little of the episode is left
STATE_FIELDS = ("x", "y", "heading", "signed_speed", "long_accel", "lat_accel", "steering")


class Planner(Protocol):
    """What a fleet needs from a planner."""

    def before_tick(self, fleet: "Fleet") -> None: ...

    def choose(self, fleet: "Fleet", slot: int, planned: "SlotPlan") -> np.ndarray:
        """Normalized [longitudinal, lateral] jerk command of one vehicle."""
        ...


@dataclass
class SlotPlan:
    """What a planner gets for one vehicle. model_input is None without 2 s of history or a full centerline."""

    plan: NativePlan
    model_input: ModelInput | None = None


class Fleet:
    def __init__(
        self, map_path: str, agent_count: int, seed: int, density: str, background_share: float = BACKGROUND_SHARE
    ) -> None:
        self.env = PlannerDrive(**scene_settings(map_path, agent_count, seed))
        try:
            self._start(agent_count, seed, density, background_share)
        except BaseException:
            self.env.close()
            raise

    def _start(self, agent_count: int, seed: int, density: str, background_share: float) -> None:
        env = self.env
        env.reset(seed=seed)
        self.map_path = str(env.map_files[0])
        self.agents = list(env.get_state()[0]["active_agent_indices"])
        if len(self.agents) != agent_count:
            raise ValueError(f"The map holds {len(self.agents)} vehicles, expected {agent_count}")
        gathering = Gathering(env, self.agents, density, seed)
        unplaced = gathering.run()
        self.unplaced_slots = sorted(int(slot) for slot in unplaced)  # left at their spawn, driven by native PDM
        self.placement_counts = dict(gathering.counts)
        self.yellow_decisions = {agent: {} for agent in self.agents}
        self.history = [deque(maxlen=HISTORY_FRAMES) for _ in self.agents]
        self.tick = 0
        self.judges = [self._first_judge(agent) for agent in self.agents]
        self.active = np.array([judge is not None for judge in self.judges], bool)
        self._choose_background(unplaced, seed, background_share)
        self._plan_all()

    def _first_judge(self, agent: int) -> SlotJudge | None:
        kin = self.env.get_agent_kinematics(agent)
        if not is_driving(kin):
            return None
        task = native_task(self.map_path, self.env.get_agent_goal_state(agent), kin)
        return None if task is None else SlotJudge(self.map_path, task, kin)

    def _choose_background(self, unplaced: set[int], seed: int, background_share: float) -> None:
        ready = [slot for slot in range(len(self.agents)) if self.active[slot] and slot not in unplaced]
        count = int(background_share * len(ready))
        chosen = scene_rng(seed, ROLES).permutation(ready)[:count] if count else []
        for slot in {*map(int, chosen), *unplaced}:
            self.judges[slot], self.active[slot] = None, False
        if not self.active.any():
            raise ValueError("No planner vehicle is left in this scene")
        self.background = BackgroundDrivers(chosen, seed)

    def step(self, planner: Planner) -> dict[int, dict[str, str]]:
        """Drive one tick. Returns the events of the tick by slot."""
        planner.before_tick(self)
        actions = np.zeros_like(self.env.actions)
        for slot, planned in enumerate(self.plans):
            if planned is None and self.env.masks[slot]:
                planned = SlotPlan(self.query_plan(slot))  # background or finished vehicle: native plan only
            if planned is not None:
                actions[slot] = planner.choose(self, slot, planned)
        self.background.limit(self.env, self.agents, actions)
        self.env.step(actions)
        self.tick += 1
        events = self._judge_all()
        self._plan_all()
        return events

    def query_plan(self, slot: int) -> NativePlan:
        agent = self.agents[slot]
        return query_plan(self.env, agent, self.yellow_decisions[agent])

    def kinematics(self, slot: int) -> Kinematics:
        return self.env.get_agent_kinematics(self.agents[slot])

    def states(self) -> np.ndarray:
        """Float64 [vehicle, STATE_FIELDS] of all vehicles, background included."""
        rows = [self.env.get_agent_kinematics(agent)["state"] for agent in self.agents]
        return np.asarray(rows, dtype=np.float64)

    def close(self) -> None:
        self.env.close()

    def _plan_all(self) -> None:
        """Query every planner vehicle's native plan and build the learned model's features from its last 2 s."""
        self.plans: list[SlotPlan | None] = []
        for slot, history in enumerate(self.history):
            if not self.active[slot] or not self.env.masks[slot]:
                history.clear()
                self.plans.append(None)
                continue
            plan = self.query_plan(slot)
            history.append(HistoryFrame.from_native(self.tick * TICK_S, plan))
            full_centerline = len(plan["centerline_world_se2"]) == CENTERLINE_POINTS
            usable = len(history) == HISTORY_FRAMES and plan["valid"] and full_centerline
            self.plans.append(SlotPlan(plan, build_model_input(list(history), plan) if usable else None))

    def _judge_all(self) -> dict[int, dict[str, str]]:
        events = {}
        for slot in map(int, np.flatnonzero(self.active)):
            kin = self.kinematics(slot)
            judge = self.judges[slot]
            assert judge is not None  # every active vehicle has a judge
            outcome = judge.step(kin)
            if outcome is None:
                continue
            events[slot] = {"outcome": outcome}
            self.active[slot] = False
            if outcome == GOAL and self.tick < LAST_NEW_GOAL_TICK:
                events[slot]["next_goal"] = self._next_goal(slot, kin, judge)
        return events

    def _next_goal(self, slot: int, kin: Kinematics, judge: SlotJudge) -> str:
        """Start judging the vehicle's next native goal. Returns 'started' or why the vehicle is finished."""
        refusal = self._refuse_next_goal(slot, kin, judge)
        if refusal is not None:
            return refusal
        goal_state = self.env.get_agent_goal_state(self.agents[slot])
        cursor = max(0, goal_state["current_route_idx"])
        lanes = goal_state["route_lanes"]
        if not lanes or cursor >= len(lanes):
            return "no_route"
        if not goal_state["goal_count"] or goal_state["current_goal_idx"] >= goal_state["goal_count"]:
            return "no_goal"
        if np.array_equal(goal_state["goals_world_xyz"][-1][XY], judge.task.goal_xy):
            return "stale_goal"
        if len(lanes) - cursor > MAX_ROUTE_LANES:
            return "route_too_long"
        task = native_task(self.map_path, goal_state, kin, from_current_lane=True)
        if task is None and kin["current_lane_idx"] == lanes[cursor] == goal_state["goal_lanes"][-1]:
            # A later parallel lane can lie nearer to the vehicle than its own sparse lane: judge its own lane only.
            goal_state = {**goal_state, "route_lanes": lanes[: cursor + 1]}
            task = native_task(self.map_path, goal_state, kin, from_current_lane=True)
        if task is None:
            return "goal_not_on_route"
        distance_m = np.linalg.norm(np.asarray(kin["state"][XY]) - task.goal_xy)
        if task.goal_route_m <= GOAL_ALONG_M and distance_m <= GOAL_RADIUS_M:
            return "already_there"
        self.judges[slot] = SlotJudge(self.map_path, task, kin)
        self.active[slot] = True
        return "started"

    def _refuse_next_goal(self, slot: int, kin: Kinematics, judge: SlotJudge) -> str | None:
        if kin["removed"] or kin["stopped"] or not is_driving(kin) or not self.env.masks[slot]:
            return "not_driving"
        collision, offroad, red, stop_sign = infraction_flags(kin)
        if collision or offroad or stop_sign or (red and not judge.red_dismissed):
            return "infraction_at_goal"
        return None
