import pytest
import torch

from go2_stride.genesis.env import VelocityTrackingConfig
from go2_stride.genesis.hip_reward import moving_hip_position_cost


def test_hip_cost_is_disabled_by_default_and_validates_configuration():
    assert VelocityTrackingConfig().hip_pos == 0.0
    for weight in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="Hip position weight"):
            VelocityTrackingConfig(hip_pos=weight)
    for scale in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="Hip position lateral scale"):
            VelocityTrackingConfig(hip_pos_lateral_scale=scale)


def test_hip_cost_is_symmetric_and_relaxes_by_lateral_share():
    offset = torch.tensor([0.10, -0.10, 0.15, -0.15])
    errors = torch.stack((offset, -offset, offset, -offset, offset, -offset, offset, -offset))
    commands = torch.tensor(
        [
            [0.35, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.35, 0.25, 0.0],
            [0.35, -0.25, 0.0],
            [2.5, 0.05, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.6],
            [0.0, 0.4, 0.0],
        ]
    )
    expected = offset.square().sum() * torch.tensor(
        [1.0, 1.0, 0.7916667, 0.7916667, 0.9901961, 0.0, 1.0, 0.5]
    )
    torch.testing.assert_close(moving_hip_position_cost(errors, commands, 0.5), expected)
