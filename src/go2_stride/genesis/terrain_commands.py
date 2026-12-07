"""Bounded command sequences for a subset of terrain crossings in training."""

import torch

from go2_stride.interface import COMMAND_LIMITS


class TerrainManeuvers:
    def __init__(
        self,
        eligible: torch.Tensor,
        fraction: float,
        start_x_m: float,
        period_s: float,
        seed: int,
    ) -> None:
        self.eligible = eligible
        self.fraction = fraction
        self.start_x_m = start_x_m
        self.stop_steps = max(1, round(1.2 / period_s))
        self.turn_steps = max(1, round(0.8 / period_s))
        self.generator = torch.Generator(device=eligible.device).manual_seed(seed)
        self.selected = torch.zeros_like(eligible)
        self.first_turn = torch.ones_like(eligible, dtype=torch.float32)
        self.start_step = torch.full_like(eligible, -1, dtype=torch.long)

    def reset(self, done: torch.Tensor) -> None:
        draw = torch.rand(self.eligible.shape, device=done.device, generator=self.generator)
        selected = self.eligible & (draw < self.fraction)
        self.selected.copy_(torch.where(done, selected, self.selected))
        sign = torch.where(draw < self.fraction / 2, -1.0, 1.0)
        self.first_turn.copy_(torch.where(done, sign, self.first_turn))
        self.start_step.masked_fill_(done, -1)

    def commands(
        self, crossing_commands: torch.Tensor, episode_steps: torch.Tensor, base_x_m: torch.Tensor
    ) -> torch.Tensor:
        start = (
            self.selected
            & (self.start_step < 0)
            & (episode_steps > 0)
            & (base_x_m >= self.start_x_m)
        )
        self.start_step.copy_(torch.where(start, episode_steps, self.start_step))
        elapsed = episode_steps - self.start_step
        active = self.start_step >= 0
        stop = active & (elapsed < self.stop_steps)
        turn_elapsed = elapsed - self.stop_steps
        turning = active & (turn_elapsed >= 0) & (turn_elapsed < 2 * self.turn_steps)
        first = turn_elapsed < self.turn_steps
        sign = torch.where(first, self.first_turn, -self.first_turn)
        vx = crossing_commands[:, 0] * torch.where(first, 0.8, 1.2)
        vx = vx.clamp(max=COMMAND_LIMITS[0])
        turn_commands = torch.stack((vx, 0.10 * sign, 0.30 * sign), dim=-1)
        commands = torch.where(turning[:, None], turn_commands, crossing_commands)
        return torch.where(stop[:, None], 0.0, commands)
