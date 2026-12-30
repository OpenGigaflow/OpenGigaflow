"""Read-only vehicle queries."""

import numpy as np

from ..layout import XY, Kinematics
from .drive import PlannerDrive


INFRACTION_NAMES = ("COLLISION", "OFFROAD", "RED_LIGHT", "STOP_SIGN")
INFRACTION_KEYS = ("collision", "offroad", "red_light", "stop_sign")


def is_driving(kinematics: Kinematics) -> bool:
    """True while the vehicle is simulated: not masked, removed, stopped or waiting for a reset."""
    halted = kinematics["removed"] or kinematics["stopped"] or kinematics["autoreset_pending"]
    return bool(kinematics["mask"] and not halted)


def infraction_flags(kinematics: Kinematics) -> tuple[bool, ...]:
    """Booleans in INFRACTION_NAMES order."""
    return tuple(kinematics[key] for key in INFRACTION_KEYS)


def physical_state(kinematics: Kinematics) -> np.ndarray:
    """Float32 [x, y, heading, speed, long. accel, lat. accel, steering] in the engine's local frame."""
    state = np.asarray(kinematics["state"], np.float32).copy()
    state[XY] = kinematics["native_local_xy"]
    return state


def actuation_limits(kinematics: Kinematics) -> dict[str, float]:
    conditioning = kinematics["conditioning"]
    return {
        "max_speed_mps": kinematics["max_speed_mps"],
        "c_throttle": conditioning["throttle"],
        "c_steer": conditioning["steer"],
        "c_acc": conditioning["accel"],
    }


def standstill_deadband(env: PlannerDrive) -> float:
    """The engine applies its standstill deadband only under evaluation semantics."""
    return env.eval_standstill_jerk_deadband_mps3 if env.eval_mode or env.cosim_eval_semantics else 0.0
