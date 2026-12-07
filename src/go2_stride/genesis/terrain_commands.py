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


class RampEdgeStand:
    """Select ramp episodes, hold zero at the visible drop, then resume."""

    def __init__(self, eligible: torch.Tensor, fraction: float, period_s: float, seed: int) -> None:
        self.eligible = eligible
        self.fraction = fraction
        self.stop_steps = max(1, round(1.2 / period_s))
        self.generator = torch.Generator(device=eligible.device).manual_seed(seed)
        self.selected = torch.zeros_like(eligible)
        self.counted = torch.zeros_like(eligible)
        self.start_step = torch.full_like(eligible, -1, dtype=torch.long)
        self.step_count = self.start_step.new_zeros(())
        self.episode_count = self.start_step.new_zeros(())

    def reset(self, done: torch.Tensor) -> None:
        draw = torch.rand(self.eligible.shape, device=done.device, generator=self.generator)
        self.selected.copy_(
            torch.where(done, self.eligible & (draw < self.fraction), self.selected)
        )
        self.start_step.masked_fill_(done, -1)
        self.counted.masked_fill_(done, False)

    def resumed(self, episode_steps: torch.Tensor) -> torch.Tensor:
        return (self.start_step >= 0) & (episode_steps - self.start_step >= self.stop_steps)

    def apply(
        self,
        commands: torch.Tensor,
        episode_steps: torch.Tensor,
        visible: torch.Tensor,
        ready: torch.Tensor,
    ) -> torch.Tensor:
        start = self.selected & (self.start_step < 0) & visible & ready
        self.start_step.copy_(torch.where(start, episode_steps, self.start_step))
        stopping = (self.start_step >= 0) & ~self.resumed(episode_steps)
        return commands.masked_fill(stopping[:, None], 0)

    def record(self, visible: torch.Tensor, commands: torch.Tensor) -> None:
        covered = self.selected & visible & (commands == 0).all(dim=-1)
        self.step_count += covered.sum()
        self.episode_count += (covered & ~self.counted).sum()
        self.counted |= covered

    def metrics(self) -> dict[str, int]:
        return {
            "visible_zero_command_steps": self.step_count.item(),
            "visible_zero_command_episodes": self.episode_count.item(),
        }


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
        self.phase = torch.zeros_like(self.start_step)

    def reset(self, done: torch.Tensor) -> None:
        draw = torch.rand(self.eligible.shape, device=done.device, generator=self.generator)
        selected = self.eligible & (draw < self.fraction)
        self.selected.copy_(torch.where(done, selected, self.selected))
        sign = torch.where(draw < self.fraction / 2, -1.0, 1.0)
        self.first_turn.copy_(torch.where(done, sign, self.first_turn))
        self.start_step.masked_fill_(done, -1)
        self.phase.masked_fill_(done, ManeuverPhase.INACTIVE)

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
        self.phase.fill_(ManeuverPhase.INACTIVE)
        self.phase.masked_fill_(active, ManeuverPhase.RESUMED)
        self.phase.masked_fill_(stop, ManeuverPhase.STOP)
        self.phase.masked_fill_(turning & first, ManeuverPhase.FIRST_TURN)
        self.phase.masked_fill_(turning & ~first, ManeuverPhase.SECOND_TURN)
        sign = torch.where(first, self.first_turn, -self.first_turn)
        vx = crossing_commands[:, 0] * torch.where(first, 0.8, 1.2)
        vx = vx.clamp(max=COMMAND_LIMITS[0])
        turn_commands = torch.stack((vx, 0.10 * sign, 0.30 * sign), dim=-1)
        commands = torch.where(turning[:, None], turn_commands, crossing_commands)
        return torch.where(stop[:, None], 0.0, commands)
