"""Matched command schedules for learning entry into a pure turn."""

from math import isclose

import torch
from torch.nn.functional import one_hot


class TurnEntryCurriculum:
    """Apply the scheduled episode to a fixed, direction-balanced set of flat lanes."""

    phases = ("prelude_forward", "prelude_stop", "pure_turn", "final_stop")

    def __init__(
        self,
        flat_envs: torch.Tensor,
        count: int,
        order: str,
        period_s: float,
        episode_steps: int,
    ) -> None:
        if count < 2 or count % 2 or count > flat_envs.numel():
            raise ValueError("Turn-entry curriculum needs an even count of available flat lanes")
        if order not in ("stop-last", "forward-last"):
            raise ValueError("Invalid turn-entry prelude order")
        second = round(1 / period_s)
        if not isclose(second * period_s, 1.0, abs_tol=1e-8) or episode_steps < 12 * second:
            raise ValueError(
                "Turn-entry curriculum needs whole-second intervals and 12-second episodes"
            )
        self.envs = flat_envs[:count]
        self.entry_tick = 4 * second
        device = flat_envs.device
        self._phase = torch.full((episode_steps + 1,), 3, device=device, dtype=torch.long)
        self._phase[: self.entry_tick] = 1
        walk_start = second if order == "forward-last" else 0
        self._phase[walk_start : walk_start + 3 * second] = 0
        self._phase[self.entry_tick : 10 * second] = 2
        self._commands = torch.tensor(
            ((0.50, 0, 0), (0, 0, 0), (0, 0, 0.40), (0, 0, 0)), device=device
        )
        self._direction = torch.ones(count, device=device)
        self._direction[count // 2 :] = -1
        self._samples = torch.zeros((2, 4), device=device, dtype=torch.long)
        self._entries = torch.zeros((2, 3), device=device, dtype=torch.long)
        self._entry_speed_sum = torch.zeros(2, device=device)
        self._contact_weights = torch.tensor((1, 2, 4, 8), device=device, dtype=torch.long)
        self._entry_contacts = torch.zeros((2, 16), device=device, dtype=torch.long)
        self._terminated = torch.zeros(2, device=device, dtype=torch.long)

    def apply(self, commands: torch.Tensor, episode_steps: torch.Tensor) -> None:
        targets = self._commands[self._phase[episode_steps[self.envs]]]
        targets[:, 2] *= self._direction
        commands[self.envs] = targets

    def record(
        self,
        episode_steps: torch.Tensor,
        base_velocity: torch.Tensor,
        foot_contact: torch.Tensor,
        terminated: torch.Tensor,
    ) -> None:
        ticks = episode_steps[self.envs]
        executed = self._phase[ticks - 1]
        self._samples.add_(one_hot(executed, 4).view(2, -1, 4).sum(dim=1))
        ended = terminated[self.envs]
        self._terminated.add_(ended.view(2, -1).sum(dim=1))
        entry = (ticks == self.entry_tick) & ~ended
        speed_m_s = base_velocity[self.envs, :2].norm(dim=1)
        outcomes = torch.stack(
            (entry, entry & (speed_m_s <= 0.08), entry & (speed_m_s >= 0.30)), dim=1
        )
        self._entries.add_(outcomes.view(2, -1, 3).sum(dim=1))
        self._entry_speed_sum.add_(torch.where(entry, speed_m_s, 0).view(2, -1).sum(dim=1))
        contact_code = (foot_contact[self.envs] * self._contact_weights).sum(dim=1)
        contacts = one_hot(contact_code, 16) * entry[:, None]
        self._entry_contacts.add_(contacts.view(2, -1, 16).sum(dim=1))

    def metrics(self) -> dict:
        return {
            direction: {
                "command_steps": dict(zip(self.phases, samples, strict=True)),
                "entry_count": entries[0],
                "settled_entries": entries[1],
                "moving_entries": entries[2],
                "entry_mean_planar_speed_m_s": speed_sum / entries[0] if entries[0] else None,
                "entry_contact_masks": contacts,
                "early_terminations": terminated,
            }
            for direction, samples, entries, speed_sum, contacts, terminated in zip(
                ("left", "right"),
                self._samples.tolist(),
                self._entries.tolist(),
                self._entry_speed_sum.tolist(),
                self._entry_contacts.tolist(),
                self._terminated.tolist(),
                strict=True,
            )
        }
