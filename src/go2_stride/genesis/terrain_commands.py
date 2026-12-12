"""Bounded command sequences for a subset of terrain crossings in training."""

from enum import IntEnum

import torch

from go2_stride.interface import COMMAND_LIMITS


class ManeuverPhase(IntEnum):
    INACTIVE = 0
    STOP = 1
    FIRST_TURN = 2
    SECOND_TURN = 3
    RESUMED = 4


def maneuver_step_counts(
    sampled_phases: torch.Tensor, kinds: torch.Tensor, kind_names: tuple[str, ...]
) -> dict:
    phase_count = len(ManeuverPhase)
    bins = kinds * phase_count + sampled_phases
    counts = torch.bincount(bins.flatten(), minlength=len(kind_names) * phase_count)
    by_kind = counts.reshape(len(kind_names), phase_count).tolist()
    phases = tuple(phase.name.lower() for phase in ManeuverPhase if phase != ManeuverPhase.INACTIVE)
    return {
        kind: dict(zip(phases, steps[1:], strict=True))
        for kind, steps in zip(kind_names, by_kind, strict=True)
    }


class TerrainManeuvers:
    def __init__(
        self,
        eligible: torch.Tensor,
        fraction: float,
        start_x_m: float,
        period_s: float,
        seed: int,
        stop_s: float = 1.2,
        forward_speed_limit_m_s: float = COMMAND_LIMITS[0],
        obstacle_start_positions_m: tuple[float, ...] = (),
        obstacle_mask: torch.Tensor | None = None,
    ) -> None:
        self.eligible = eligible
        self.forward_speed_limit_m_s = forward_speed_limit_m_s
        self.fraction = fraction
        self.start_x_m = start_x_m
        self.obstacle_mask = obstacle_mask
        self.obstacle_generator = None
        if obstacle_start_positions_m:
            self.start_x_m = torch.full_like(eligible, start_x_m, dtype=torch.float32)
            self.obstacle_start_positions_m = self.start_x_m.new_tensor(obstacle_start_positions_m)
            self.obstacle_generator = torch.Generator(device=eligible.device).manual_seed(seed + 1)
        self.started = torch.zeros_like(eligible)
        self.stop_steps = max(1, round(stop_s / period_s))
        self.turn_steps = max(1, round(0.8 / period_s))
        self.generator = torch.Generator(device=eligible.device).manual_seed(seed)
        self.selected = torch.zeros_like(eligible)
        self.first_turn = torch.ones_like(eligible, dtype=torch.float32)
        self.start_step = torch.full_like(eligible, -1, dtype=torch.long)
        self.phase = torch.zeros_like(self.start_step)

    def reset(self, done: torch.Tensor) -> None:
        draw = torch.rand(self.eligible.shape, device=done.device, generator=self.generator)
        selected = self.eligible & (draw < self.fraction)
        self.selected.copy_(torch.where(done, selected, self.selected))
        sign = torch.where(draw < self.fraction / 2, -1.0, 1.0)
        self.first_turn.copy_(torch.where(done, sign, self.first_turn))
        self.start_step.masked_fill_(done, -1)
        self.phase.masked_fill_(done, ManeuverPhase.INACTIVE)
        if self.obstacle_generator is not None:
            index = torch.randint(
                len(self.obstacle_start_positions_m),
                done.shape,
                device=done.device,
                generator=self.obstacle_generator,
            )
            position = self.obstacle_start_positions_m[index]
            self.start_x_m.copy_(torch.where(done & self.obstacle_mask, position, self.start_x_m))

    def commands(
        self, crossing_commands: torch.Tensor, episode_steps: torch.Tensor, base_x_m: torch.Tensor
    ) -> torch.Tensor:
        start = (
            self.selected
            & (self.start_step < 0)
            & (episode_steps > 0)
            & (base_x_m >= self.start_x_m)
        )
        self.started.copy_(start)
        self.start_step.copy_(torch.where(start, episode_steps, self.start_step))
        elapsed = episode_steps - self.start_step
        active = self.start_step >= 0
        stop = active & (elapsed < self.stop_steps)
        turn_elapsed = elapsed - self.stop_steps
        turning = active & (turn_elapsed >= 0) & (turn_elapsed < 2 * self.turn_steps)
        first = turn_elapsed < self.turn_steps
        self.phase.fill_(ManeuverPhase.INACTIVE)
        self.phase.masked_fill_(active, ManeuverPhase.RESUMED)
        self.phase.masked_fill_(stop, ManeuverPhase.STOP)
        self.phase.masked_fill_(turning & first, ManeuverPhase.FIRST_TURN)
        self.phase.masked_fill_(turning & ~first, ManeuverPhase.SECOND_TURN)
        sign = torch.where(first, self.first_turn, -self.first_turn)
        vx = crossing_commands[:, 0] * torch.where(first, 0.8, 1.2)
        vx = vx.clamp(max=self.forward_speed_limit_m_s)
        turn_commands = torch.stack((vx, 0.10 * sign, 0.30 * sign), dim=-1)
        commands = torch.where(turning[:, None], turn_commands, crossing_commands)
        return torch.where(stop[:, None], 0.0, commands)
