import pytest
import torch

from go2_stride.genesis.terrain_rewards import (
    climb_posture_scales,
    climb_terrain_mask,
    feet_stumble_mask,
)


@pytest.mark.parametrize("include_rough", (False, True))
def test_posture_scales_preserve_flat_and_ramp_rows(include_rough):
    names = ("flat", "ramp", "stairs", "obstacles", "rough", "rubble")
    kinds = torch.arange(len(names))
    scales = (0.25, 0.50, 0.50)
    mask = climb_terrain_mask(kinds, names, include_rough=include_rough)
    actual = climb_posture_scales(mask, scales)
    assert actual is not None
    expected = torch.ones(len(names), 3)
    expected[2 : 6 if include_rough else 4] = torch.tensor(scales)
    torch.testing.assert_close(actual, expected)
    assert climb_posture_scales(mask, (1, 1, 1)) is None


def test_stumble_uses_horizontal_norm_absolute_vertical_force_and_strict_threshold():
    force = torch.zeros(5, 4, 3)
    force[0, 1] = torch.tensor([3.0, 4.0, -1.0])
    force[1, 2] = torch.tensor([4.0, 0.0, 1.0])
    force[2, 0] = torch.tensor([0.0, 0.0, -5.0])
    force[3, 3] = torch.tensor([0.0, -2.0, 0.0])
    torch.testing.assert_close(feet_stumble_mask(force), torch.tensor([1, 0, 0, 1, 0]).bool())
