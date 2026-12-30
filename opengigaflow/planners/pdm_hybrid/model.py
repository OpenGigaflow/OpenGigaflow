"""PDM-Offset network of autonomousvision/tuplan_garage (Apache-2.0), with its released parameter names.

Copyright 2023 Daniel Dauner, Marcel Hallgarten, Andreas Geiger, Kashyap Chitta.
"""

from pathlib import Path

import torch
from torch import nn

from ..checkpoints import frozen, load_lightning_weights, load_manifest_weights
from ..layout import LEARNED_POSES, PoseCol
from .features import CENTERLINE_POINTS, HISTORY_FRAMES, HISTORY_STRIDE


OFFICIAL_SHA256 = "7fdc0a2736093289ae856817ee90b2e30d74f316a64f21f5e8f2555fb9895ac3"
HISTORY_INPUTS = ("ego_position", "ego_velocity", "ego_acceleration")
WIDTH = 512
DROPOUT = 0.1
POSE_SIZE = len(PoseCol)
HISTORY_SAMPLES = (HISTORY_FRAMES + HISTORY_STRIDE - 1) // HISTORY_STRIDE


class PDMOffsetModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.state_encoding = nn.Sequential(
            nn.Linear(HISTORY_SAMPLES * len(HISTORY_INPUTS) * POSE_SIZE, WIDTH), nn.ReLU()
        )
        self.centerline_encoding = nn.Sequential(nn.Linear(CENTERLINE_POINTS * POSE_SIZE, WIDTH), nn.ReLU())
        self.trajectory_encoding = nn.Sequential(nn.Linear(LEARNED_POSES * POSE_SIZE, WIDTH), nn.ReLU())
        self.planner_head = nn.Sequential(
            nn.Linear(3 * WIDTH, WIDTH),
            nn.Dropout(DROPOUT),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, LEARNED_POSES * POSE_SIZE),
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = len(features["ego_position"])
        history = torch.cat([features[name].reshape(batch, -1).float() for name in HISTORY_INPUTS], dim=-1)
        trajectory = features["planner_trajectory"].reshape(batch, -1).float()
        centerline = features["planner_centerline"].reshape(batch, -1).float()
        encoded = [
            self.state_encoding(history),
            self.centerline_encoding(centerline),
            self.trajectory_encoding(trajectory),
        ]
        correction = self.planner_head(torch.cat(encoded, dim=-1))
        return (trajectory + correction).reshape(batch, LEARNED_POSES, POSE_SIZE)


def load_offset_model(path: str | Path) -> PDMOffsetModel:
    """Accepts the released pdm_offset_checkpoint.ckpt, or a JSON manifest next to a plain tensor file."""
    path = Path(path)
    weights = load_manifest_weights(path) if path.suffix == ".json" else load_lightning_weights(path, OFFICIAL_SHA256)
    return frozen(PDMOffsetModel(), weights)
