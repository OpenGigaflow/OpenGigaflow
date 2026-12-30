"""DDIM update with the noise schedule of the released SAH-Drive model.

Adapted from diffusers DDIMScheduler (Apache-2.0, see third_party/sah_drive/LICENSE.diffusers).
"""

import torch


BETA_FIRST, BETA_LAST = 0.0001, 0.02


class DDIM:
    def __init__(self, noise_levels: int, steps: int, device: torch.device) -> None:
        if not 1 <= steps <= noise_levels:
            raise ValueError("DDIM needs between one step and one step per noise level")
        self.stride = noise_levels // steps
        self.levels = range((steps - 1) * self.stride, -1, -self.stride)
        alphas = 1 - torch.linspace(BETA_FIRST**0.5, BETA_LAST**0.5, noise_levels) ** 2
        self.cumulative = alphas.cumprod(0).to(device)
        self.alphas = alphas.to(device)

    def eta(self, level: int) -> torch.Tensor:
        """Share of fresh noise. Level 0 reads alphas[-1], as the released sampler does."""
        alpha, previous = self.alphas[level], self.alphas[level - 1]
        return ((1 - previous) / (1 - alpha)).sqrt() * ((1 - alpha) / previous).sqrt()

    def step(
        self, predicted_noise: torch.Tensor, level: int, sample: torch.Tensor, fresh_noise: torch.Tensor
    ) -> torch.Tensor:
        current = self.cumulative[level]
        next_level = level - self.stride
        following = self.cumulative[next_level] if next_level >= 0 else torch.ones_like(current)
        clean = ((sample - (1 - current).sqrt() * predicted_noise) / current.sqrt()).clamp(-1, 1)
        variance = ((1 - following) / (1 - current)) * (1 - current / following)
        deviation = self.eta(level) * variance.sqrt()
        direction = (1 - following - deviation**2).sqrt() * predicted_noise
        return following.sqrt() * clean + direction + deviation * fresh_noise
