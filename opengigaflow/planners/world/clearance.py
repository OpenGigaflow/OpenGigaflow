"""Check that a vehicle placed at a pose touches nobody now or during the next tick."""

from dataclasses import dataclass

import numpy as np

from ..layout import BOX_SIZE, TICK_S, XY, BoxCol, Kinematics, heading_vector
from ..native.drive import PlannerDrive


SIDE_MARGIN_M = 0.05
HEIGHT_GATE_M = 2.0  # vehicles further apart in height are on different levels of the road
PARALLEL_SPEED_MPS = 1e-7


@dataclass
class SceneBoxes:
    """One row per vehicle of the world: [x, y, z, heading, length, width] and the world velocity."""

    poses: np.ndarray
    velocities: np.ndarray

    @classmethod
    def from_env(cls, env: PlannerDrive, kinematics: list[Kinematics]) -> "SceneBoxes":
        rows = env.get_global_agent_state(include_static=True)
        poses = np.column_stack([rows[column.name.lower()] for column in BoxCol]).astype(float)
        velocities = np.zeros((len(poses), 2))
        for slot, kin in enumerate(kinematics):
            velocities[slot] = kin["velocity_world_xy"]
        return cls(poses, velocities)

    def is_clear(self, pose: np.ndarray, velocity: np.ndarray, slot: int, margin_m: float = SIDE_MARGIN_M) -> bool:
        reach = half_diagonal(pose) + half_diagonal(self.poses)
        reach += TICK_S * (np.linalg.norm(self.velocities, axis=1) + np.linalg.norm(velocity)) + 2 * margin_m
        delta = self.poses[:, : BoxCol.HEADING] - pose[: BoxCol.HEADING]
        near = (np.abs(delta[:, BoxCol.Z]) < HEIGHT_GATE_M) & (np.linalg.norm(delta[:, XY], axis=1) < reach)
        near &= np.isfinite(self.poses).all(axis=1) & (self.poses[:, BOX_SIZE] > 0.0).all(axis=1)
        near[slot] = False
        if not near.any():
            return True
        # Both boxes grow by the margin on every side to cover the acceleration of the first tick.
        enlarged, others = pose.copy(), self.poses[near].copy()
        enlarged[BOX_SIZE] += 2 * margin_m
        others[:, BOX_SIZE] += 2 * margin_m
        return not np.any(contact_times(enlarged, velocity, others, self.velocities[near]) <= TICK_S)


def half_diagonal(boxes: np.ndarray) -> np.ndarray:
    """Distance from the centre of each box to its corners."""
    return 0.5 * np.hypot(boxes[..., BoxCol.LENGTH], boxes[..., BoxCol.WIDTH])


def contact_times(
    pose: np.ndarray, velocity: np.ndarray, others: np.ndarray, other_velocities: np.ndarray
) -> np.ndarray:
    """Seconds until two moving boxes with fixed headings touch, by the separating axis test; inf if never."""
    forward = heading_vector(pose[BoxCol.HEADING])[0]
    left = np.array([-forward[1], forward[0]])
    other_forward = heading_vector(others[:, BoxCol.HEADING])
    other_left = np.column_stack([-other_forward[:, 1], other_forward[:, 0]])
    own_axes = (np.broadcast_to(forward, other_forward.shape), np.broadcast_to(left, other_left.shape))
    axes = np.stack([*own_axes, other_forward, other_left], axis=1)
    gap = np.einsum("nai,ni->na", axes, others[:, XY] - pose[XY])
    speed = np.einsum("nai,ni->na", axes, other_velocities - velocity)
    radius = 0.5 * (
        np.abs(axes @ forward) * pose[BoxCol.LENGTH]
        + np.abs(axes @ left) * pose[BoxCol.WIDTH]
        + np.abs(np.einsum("nai,ni->na", axes, other_forward)) * others[:, [BoxCol.LENGTH]]
        + np.abs(np.einsum("nai,ni->na", axes, other_left)) * others[:, [BoxCol.WIDTH]]
    )
    moving = np.abs(speed) > PARALLEL_SPEED_MPS
    divisor = np.where(moving, speed, 1.0)
    enter, leave = (-radius - gap) / divisor, (radius - gap) / divisor
    first = np.maximum(0.0, np.where(moving, np.minimum(enter, leave), -np.inf).max(axis=1))
    last = np.where(moving, np.maximum(enter, leave), np.inf).min(axis=1)
    touches = (first <= last) & (moving | (np.abs(gap) <= radius)).all(axis=1)
    return np.where(touches, first, np.inf)
