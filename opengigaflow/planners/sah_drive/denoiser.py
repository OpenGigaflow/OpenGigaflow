"""Released SAH-Drive diffusion network. Attribute names match the released checkpoint."""

import torch
from torch import nn

from opengigaflow.planners.third_party.sah_drive import (
    ParallelAttentionLayer,
    RotaryPositionEncoding,
    SinusoidalPosEmb,
    VerletStandardizer,
)

from ..layout import LEARNED_POSES, PoseCol
from .geometry import MotionCol


WIDTH = 16
POSE_SIZE = len(PoseCol)
HISTORY_FEATURES = len(MotionCol)
NOISE_LEVELS = 100
ATTENTION_LAYERS = 8
ATTENTION_REACH = 1  # every token sees itself and its direct neighbours


def _encoder(inputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH))


def _differences(sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """First and second differences along time, padded to the input length."""
    first = torch.diff(sequence, dim=1)
    second = torch.diff(first, dim=1)
    return torch.cat([first, first[:, -1:]], dim=1), torch.cat([second[:, :1], second, second[:, -1:]], dim=1)


class PathDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.standardizer = VerletStandardizer()
        self.history_encoder = _encoder(HISTORY_FEATURES)
        self.d_history_encoder = _encoder(HISTORY_FEATURES)
        self.dd_history_encoder = _encoder(HISTORY_FEATURES)
        self.sigma_encoder = nn.Sequential(SinusoidalPosEmb(WIDTH), *_encoder(WIDTH))
        self.sigma_proj_layer = nn.Linear(WIDTH * 2, WIDTH)
        self.trajectory_encoder = nn.Linear(POSE_SIZE, WIDTH)
        self.d_trajectory_encoder = nn.Linear(POSE_SIZE, WIDTH)
        self.dd_trajectory_encoder = nn.Linear(POSE_SIZE, WIDTH)
        self.pva_encoder = _encoder(WIDTH * 3)
        self.trajectory_time_embeddings = RotaryPositionEncoding(WIDTH)
        attention = {"self_attention1": True, "self_attention2": False, "rotary_pe": True}
        attention |= {"cross_attention1": False, "cross_attention2": False}
        self.global_attention_layers = nn.ModuleList(
            ParallelAttentionLayer(d_model=WIDTH, **attention) for _ in range(ATTENTION_LAYERS)
        )
        self.decoder_mlp = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, POSE_SIZE))

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        """[batch, HISTORY_SAMPLES, MotionCol] vehicle history to one token of size WIDTH per sample."""
        first, second = _differences(history)
        encoded = (self.history_encoder(history), self.d_history_encoder(first), self.dd_history_encoder(second))
        return self.pva_encoder(torch.cat(encoded, dim=2))

    def forward(self, noisy_paths: torch.Tensor, noise_level: int, history_tokens: torch.Tensor) -> torch.Tensor:
        """Predict the noise of standardized paths, flattened to one row each."""
        batch = len(noisy_paths)
        paths = noisy_paths.reshape(batch, LEARNED_POSES, POSE_SIZE)
        first, second = _differences(paths)
        encoded = (self.trajectory_encoder(paths), self.d_trajectory_encoder(first), self.dd_trajectory_encoder(second))
        tokens = torch.cat([history_tokens, self.pva_encoder(torch.cat(encoded, dim=2))], dim=1)
        sigma = torch.full((batch, 1), noise_level, device=tokens.device).float() / NOISE_LEVELS
        sigma = self.sigma_encoder(sigma).reshape(batch, 1, WIDTH).repeat(1, tokens.shape[1], 1)
        tokens = self.sigma_proj_layer(torch.cat([tokens, sigma], dim=2))
        order = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = (order[None] - order[:, None]).abs() > ATTENTION_REACH
        positions = self.trajectory_time_embeddings(order[None].repeat(batch, 1))
        for layer in self.global_attention_layers:
            tokens, _ = layer(*(tokens, None, None, None), seq1_pos=positions, seq1_sem_pos=None, attn_mask_11=hidden)
        return self.decoder_mlp(tokens[:, -LEARNED_POSES:]).reshape(batch, -1)
