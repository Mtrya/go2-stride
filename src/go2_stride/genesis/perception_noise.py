"""Training-only perturbations for a heading-frame height scan."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class HeightScanNoiseConfig:
    nominal_std_m: float = 0.0
    position_std_m: float = 0.0
    large_std_m: float = 0.0
    ramp_updates: int = 0

    def __post_init__(self) -> None:
        if any(
            not isfinite(value) or value < 0
            for value in (self.nominal_std_m, self.position_std_m, self.large_std_m)
        ):
            raise ValueError("Height scan noise magnitudes must be finite and nonnegative")
        if type(self.ramp_updates) is not int or self.ramp_updates < 0:
            raise ValueError("Height scan noise ramp must be a nonnegative number of updates")

    @property
    def enabled(self) -> bool:
        return bool(self.nominal_std_m or self.position_std_m or self.large_std_m)


class HeightScanNoise:
    """Sample a mapping condition and common scan offset for each episode."""

    def __init__(self, config: HeightScanNoiseConfig, num_envs: int, device, seed: int) -> None:
        self.config = config
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.height_generator = torch.Generator(device=device).manual_seed(seed ^ 0x10000)
        self.mode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.offset_xy = torch.zeros(num_envs, 2, device=device)
        self.boundaries = self.offset_xy.new_tensor([0.60, 0.90])
        self.height_std = self.offset_xy.new_tensor(
            [config.nominal_std_m, config.nominal_std_m, config.large_std_m]
        )
        self.set_update(0)

    def set_update(self, completed_updates: int) -> None:
        ramp = self.config.ramp_updates
        self.scale = min(completed_updates / ramp, 1.0) if ramp else 1.0

    def reset(self, done: torch.Tensor) -> None:
        draw = torch.rand(self.mode.shape, device=self.mode.device, generator=self.generator)
        mode = torch.bucketize(draw, self.boundaries, right=True)
        offset = torch.randn(
            self.offset_xy.shape, device=self.mode.device, generator=self.generator
        )
        self.mode.copy_(torch.where(done, mode, self.mode))
        offset = torch.where(mode[:, None] == 1, offset, 0.0)
        self.offset_xy.copy_(torch.where(done[:, None], offset, self.offset_xy))

    def positions(self, nominal_xy: torch.Tensor) -> torch.Tensor:
        if not self.scale:
            return nominal_xy
        return nominal_xy + (self.config.position_std_m * self.scale) * self.offset_xy[:, None, :]

    def heights(self, nominal_heights: torch.Tensor) -> torch.Tensor:
        if not self.scale:
            return nominal_heights
        noise = torch.randn(
            nominal_heights.shape,
            dtype=nominal_heights.dtype,
            device=nominal_heights.device,
            generator=self.height_generator,
        )
        return nominal_heights + noise * (self.scale * self.height_std[self.mode, None])


class TerrainEntryRandomization:
    """Keep per-episode prelude waits and spawn offsets for eligible courses."""

    def __init__(self, eligible: torch.Tensor, max_wait_steps: int, max_offset_m: float, seed: int):
        self.eligible = eligible
        self.max_wait_steps = max_wait_steps
        self.max_offset_m = max_offset_m
        self.generator = torch.Generator(device=eligible.device).manual_seed(seed)
        self.wait_steps = torch.zeros_like(eligible, dtype=torch.long)
        self.offset_m = torch.zeros_like(eligible, dtype=torch.float32)

    def reset(self, done: torch.Tensor) -> None:
        mask = done & self.eligible
        if self.max_wait_steps:
            wait_steps = torch.randint(
                self.max_wait_steps + 1,
                self.wait_steps.shape,
                device=mask.device,
                generator=self.generator,
            )
            self.wait_steps.copy_(torch.where(mask, wait_steps, self.wait_steps))
        if self.max_offset_m:
            offset = torch.rand(self.offset_m.shape, device=mask.device, generator=self.generator)
            offset = (2 * offset - 1) * self.max_offset_m
            self.offset_m.copy_(torch.where(mask, offset, self.offset_m))

    def waiting(self, episode_steps: torch.Tensor) -> torch.Tensor:
        return episode_steps < self.wait_steps


def validate_terrain_entry_offset(
    max_offset_m: float, spawn_x_m: float, terrain_start_x_m: float
) -> None:
    if max_offset_m and spawn_x_m + max_offset_m >= terrain_start_x_m:
        raise ValueError("The maximum terrain entry offset must leave the base before the entrance")
