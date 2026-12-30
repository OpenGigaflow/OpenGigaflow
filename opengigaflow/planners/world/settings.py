"""Engine settings of the planner scenes. Only values that differ from the engine defaults are listed."""

from typing import Any

from ..layout import TICK_S


SCENARIO_TICKS = 600  # one engine episode

ENGINE_SETTINGS = {
    # vehicles are driven by the planners through jerk commands; the engine only simulates and flags
    "sdc_controller": "policy",
    "non_sdc_controller": "policy",
    "goal_source": "route",
    "goal_regen_mode": "rolling",
    "goal_reach_requires_speed": True,
    "num_goals": 2,
    "max_goal_spacing": 50.0,
    "goal_heading_max_deg": 60.0,
    "disable_stop_sign_infractions": True,
    "stop_signs_enabled": True,
    # vehicle limits
    "dt": TICK_S,
    "max_speed_mps": 20.0,
    "conditioning_speed_scale": 2.0,
    "eval_perceived_size_margin_m": 0.0,
    "cosim_eval_semantics": True,
    "inactive_agent_threshold": 0.6,
    # one scene per process, never resampled
    "num_maps": 1,
    "use_map_cache": True,
    "preload_map_cache": True,
    "scenario_length": SCENARIO_TICKS,
    "resample_frequency": 0,
    "init_step_min_horizon": 60,
    "compute_eval_metrics": False,
    "partner_blindness_trigger_prob": 0.0,
    "partner_blindness_duration_seconds": 3.0,
    "phantom_braking_duration_seconds": 3.0,
}


def scene_settings(map_path: str, agent_count: int, seed: int) -> dict[str, Any]:
    counts = dict.fromkeys(("num_agents", "min_agents_per_env", "max_agents_per_env"), agent_count)
    return {**ENGINE_SETTINGS, **counts, "seed": int(seed), "map_dir": str(map_path)}
