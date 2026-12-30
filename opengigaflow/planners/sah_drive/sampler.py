"""Sample candidate paths for many vehicles at once with the released diffusion model."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..checkpoints import frozen, load_lightning_weights
from ..layout import LEARNED_POSES
from .ddim import DDIM
from .denoiser import NOISE_LEVELS, POSE_SIZE, PathDenoiser


OFFICIAL_SHA256 = "559701440e60e0216f9b8f8ac6ae65216151e93fd80e5ff4c055332ebf769f3d"
CANDIDATES = 64
DDIM_STEPS = 20  # the released sampler takes NOISE_LEVELS steps


class DiffusionSampler:
    def __init__(
        self,
        weights_path: str | Path,
        device: str | torch.device = "cpu",
        candidates: int = CANDIDATES,
        ddim_steps: int = DDIM_STEPS,
    ) -> None:
        self.candidates = candidates
        self.device = torch.device(device)
        self.model = frozen(PathDenoiser(), load_lightning_weights(weights_path, OFFICIAL_SHA256)).to(self.device)
        self.ddim = DDIM(NOISE_LEVELS, ddim_steps, self.device)

    @torch.inference_mode()
    def sample(self, histories: list[np.ndarray], noise_keys: list[tuple[int, int]], tick: int) -> np.ndarray:
        """Rear-axle poses [vehicle, candidate, LEARNED_POSES, PoseCol]; one vehicle's do not depend on the others."""
        history = torch.from_numpy(np.stack(histories).astype(np.float32)).to(self.device)
        generators = [_noise_generator(key, tick) for key in noise_keys]

        def noise() -> torch.Tensor:
            # Always drawn on the CPU, so that the device only changes rounding.
            rows = [
                torch.randn((self.candidates, LEARNED_POSES * POSE_SIZE), generator=generator)
                for generator in generators
            ]
            return torch.cat(rows).to(self.device)

        tokens = self.model.encode_history(history).repeat_interleave(self.candidates, 0)
        paths = noise()
        for level in self.ddim.levels:
            predicted = self.model(paths, level, tokens)
            paths = self.ddim.step(predicted, level, paths, noise())
        inputs = SimpleNamespace(ego=history.repeat_interleave(self.candidates, 0))
        poses = self.model.standardizer.untransform_features(inputs, paths)
        poses = poses.reshape(len(noise_keys), self.candidates, LEARNED_POSES, POSE_SIZE).cpu().numpy()
        if not np.isfinite(poses).all():
            raise RuntimeError("The diffusion model produced nonfinite poses")
        return poses


def _noise_generator(noise_key: tuple[int, int], tick: int) -> torch.Generator:
    scene_seed, slot = noise_key
    digest = hashlib.blake2b(f"{scene_seed}:{slot}:{tick}".encode(), digest_size=8).digest()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest, "little"))
