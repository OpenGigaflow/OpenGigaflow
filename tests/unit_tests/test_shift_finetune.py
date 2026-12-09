"""SHIFT fine-tuning: the KL anchor to a frozen reference policy, its config checks, and SHIFT's dt guard."""

import pytest
import torch

import opengigaflow
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.rl import action_kl, load_config

SDC_REPLAY_MAP_DIR = "opengigaflow/resources/sdc_replay_test"
AGENTS_PER_ENV = 8


def test_action_kl_is_zero_for_the_same_policy():
    normal = torch.distributions.Normal(torch.randn(4, 2), torch.rand(4, 2) + 0.1)
    logits = torch.randn(4, 5)
    assert torch.allclose(action_kl(normal, normal), torch.zeros(4), atol=1e-6)
    assert torch.allclose(action_kl(logits, logits), torch.zeros(4), atol=1e-6)


def test_action_kl_matches_torch_kl_reference_to_current():
    reference = torch.distributions.Normal(torch.randn(4, 2), torch.rand(4, 2) + 0.1)
    current = torch.distributions.Normal(torch.randn(4, 2), torch.rand(4, 2) + 0.1)
    expected = torch.distributions.kl_divergence(reference, current).sum(1)
    assert torch.allclose(action_kl(reference, current), expected, atol=1e-6)

    reference_logits, current_logits = torch.randn(4, 5), torch.randn(4, 5)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=reference_logits), torch.distributions.Categorical(logits=current_logits)
    )
    assert torch.allclose(action_kl(reference_logits, current_logits), expected, atol=1e-6)


def test_kl_coef_requires_a_reference_checkpoint():
    args = load_config("opengigaflow", overrides=[])
    invalid = {**args, "train": {**args["train"], "kl_coef": 0.01, "kl_reference_path": None}}
    with pytest.raises(opengigaflow.APIUsageError, match="kl_reference_path"):
        validate_opengigaflow_config(invalid, "test")


def test_observed_shift_requires_reward_conditioning():
    args = load_config("opengigaflow", overrides=[])
    invalid = {
        **args,
        "env": {
            **args["env"],
            "reward_conditioning": False,
            "reward_randomization": False,
            "reward_shift_conditioning": True,
        },
    }
    with pytest.raises(opengigaflow.APIUsageError, match="reward_shift_conditioning"):
        validate_opengigaflow_config(invalid, "test")


def _replay_kwargs(dt, reward_shift):
    return {
        "num_agents": AGENTS_PER_ENV,
        "min_agents_per_env": AGENTS_PER_ENV,
        "max_agents_per_env": AGENTS_PER_ENV,
        "num_maps": 1,
        "map_dir": SDC_REPLAY_MAP_DIR,
        "simulation_mode": "replay",
        "control_mode": "control_sdc_only",
        "scenario_length": 50,
        "resample_frequency": 0,
        "stagger_first_episode": False,
        "dt": dt,
        "reward_shift": reward_shift,
        "seed": 3,
    }


def test_shift_rejects_a_dt_that_differs_from_the_log():
    with pytest.raises(RuntimeError):
        Drive(**_replay_kwargs(dt=0.2, reward_shift=0.005))


def test_shift_accepts_the_log_dt_and_no_shift_accepts_any_dt():
    Drive(**_replay_kwargs(dt=0.1, reward_shift=0.005)).close()
    Drive(**_replay_kwargs(dt=0.2, reward_shift=0.0)).close()
