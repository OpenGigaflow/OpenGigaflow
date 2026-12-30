"""Independent random streams of one scene, all derived from its seed."""

import numpy as np


NAMESPACE = 2_026_122_201  # arbitrary fixed constant that keeps these streams apart from other seeded generators
PLACEMENT, DRIVERS, ROLES = 1, 2, 3


def scene_rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([NAMESPACE, int(seed), stream]))
