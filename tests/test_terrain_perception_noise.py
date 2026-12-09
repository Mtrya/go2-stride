import torch

from go2_stride.genesis.perception_noise import HeightScanNoise, HeightScanNoiseConfig


def test_mapping_conditions_follow_episode_probabilities():
    config = HeightScanNoiseConfig(nominal_std_m=0.01, position_std_m=0.08, large_std_m=0.12)
    curriculum = HeightScanNoise(config, 10000, "cpu", seed=7)
    curriculum.reset(torch.ones_like(curriculum.mode, dtype=torch.bool))
    counts = curriculum.mode.bincount(minlength=3) / curriculum.mode.numel()
    torch.testing.assert_close(counts, torch.tensor([0.60, 0.30, 0.10]), rtol=0, atol=0.015)
    assert ((curriculum.offset_xy != 0).any(dim=1) == (curriculum.mode == 1)).all()
    old_mode = curriculum.mode.clone()
    old_offset = curriculum.offset_xy.clone()
    reset = torch.arange(len(old_mode)) % 2 == 0
    curriculum.reset(reset)
    torch.testing.assert_close(curriculum.mode[~reset], old_mode[~reset])
    torch.testing.assert_close(curriculum.offset_xy[~reset], old_offset[~reset])


def test_noise_ramp_starts_clean_and_keeps_common_offset_per_scan():
    config = HeightScanNoiseConfig(
        nominal_std_m=0.01, position_std_m=0.08, large_std_m=0.12, ramp_updates=10
    )
    curriculum = HeightScanNoise(config, 3, "cpu", seed=7)
    curriculum.mode.copy_(torch.tensor([0, 1, 2]))
    curriculum.offset_xy[1] = torch.tensor([1.0, -0.5])
    xy = torch.zeros(3, 1000, 2)
    heights = torch.full((3, 1000), 0.25)
    assert curriculum.positions(xy) is xy
    assert curriculum.heights(heights) is heights
    curriculum.set_update(5)
    offset = torch.tensor([[0.0, 0.0], [0.04, -0.02], [0.0, 0.0]])
    torch.testing.assert_close(curriculum.positions(xy), offset[:, None, :].expand_as(xy))
    std = (curriculum.heights(heights) - heights).std(dim=1)
    torch.testing.assert_close(std, torch.tensor([0.005, 0.005, 0.06]), atol=0, rtol=0.1)
