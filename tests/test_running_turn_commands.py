from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.train import _running_turn_step_counts
from go2_stride.interface import ControlConfig


def test_running_turns_keep_anchors_crossings_height_and_rng_aligned():
    config = VelocityTrackingConfig(
        command_ranges=((-0.9, 0.9), (-0.5, 0.5), (-1.5, 1.5)),
        command_anchor=(2, 0, 0),
        command_anchor_fraction=0.12,
    )
    count = 4096
    selected = torch.arange(count) % 3 != 0
    crossing = torch.arange(count) % 5 == 0

    def sample(settings):
        env = Go2VelocityTracking.__new__(Go2VelocityTracking)
        env.config = settings
        env.control = ControlConfig(forward_speed_limit_m_s=2.0, base_height_range_m=(0.16, 0.30))
        env.commands = torch.zeros(count, 3)
        env.num_envs = count
        env.device = "cpu"
        env.command_low, env.command_high = torch.tensor(settings.command_ranges).T
        env.command_anchor = torch.tensor(settings.command_anchor, dtype=torch.float32)
        env.terrain = SimpleNamespace(
            crossing=crossing,
            crossing_commands=torch.tensor([0.5, 0.0, 0.0]).expand(count, -1),
        )
        env.crossing_pause_steps = 0
        env._height_commands_m = torch.full((count,), 0.27)
        torch.manual_seed(1)
        env._sample_commands(selected)
        return env.commands, env._height_commands_m, torch.get_rng_state()

    control, height, rng = sample(config)
    treated, treated_height, treated_rng = sample(replace(config, running_turn_fraction=0.15))
    torch.testing.assert_close(treated[~selected | crossing], control[~selected | crossing])
    torch.testing.assert_close(treated_height, height)
    torch.testing.assert_close(treated_rng, rng)
    torch.testing.assert_close(treated[:, 0] == 2, control[:, 0] == 2)
    changed = (control != treated).any(dim=-1)
    forward, lateral, yaw = treated[changed].T
    assert ((1.4 <= forward) & (forward <= 1.8)).all()
    assert ((0.6 <= yaw.abs()) & (yaw.abs() <= 1.2)).all()
    combined = lateral != 0
    assert ((0.2 <= lateral[combined].abs()) & (lateral[combined].abs() <= 0.4)).all()
    assert (lateral[combined] * yaw[combined] < 0).all()
    control_counts = _running_turn_step_counts(control[None, ~crossing])
    treated_counts = _running_turn_step_counts(treated[None, ~crossing])
    assert control_counts["straight"] == treated_counts["straight"] > 0
    assert all(
        control_counts[name] == 0 < treated_counts[name]
        for name in ("yaw_left", "yaw_right", "combined_left_yaw", "combined_right_yaw")
    )


def test_running_turn_fraction_cannot_overlap_the_straight_anchor():
    with pytest.raises(ValueError, match="sampling budget"):
        VelocityTrackingConfig(command_anchor_fraction=0.95, running_turn_fraction=0.15)
