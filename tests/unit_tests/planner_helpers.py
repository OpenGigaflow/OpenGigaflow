"""Maps and untrained stand-in weights for the planner tests, so that they need no download."""

from pathlib import Path

import torch

from opengigaflow.planners.pdm_hybrid.model import PDMOffsetModel
from opengigaflow.planners.sah_drive.denoiser import PathDenoiser


MAPS = Path(__file__).resolve().parents[2] / "opengigaflow" / "resources" / "carla"
TOWN02, TOWN03, TOWN04, TOWN05 = (str(MAPS / f"opendrive__Town0{number}.bin") for number in (2, 3, 4, 5))
TOWN03_STRAIGHT_LANE = 12


def zero_offset_model(_path):
    """PDM-Hybrid without a learned correction: the offset head outputs zeros."""
    model = PDMOffsetModel()
    last = model.planner_head[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    return model.eval().requires_grad_(False)


def random_denoiser_weights(_path, _sha256):
    torch.manual_seed(0)
    return PathDenoiser().state_dict()
