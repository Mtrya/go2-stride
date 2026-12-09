"""Reward sustained all-feet-airborne intervals during locomotion."""

from math import isfinite

import torch


class FlightPhaseTracker:
    """Pay ``weight`` per control step once all four feet stay airborne long enough."""

    def __init__(
        self,
        *,
        weight: float,
        min_flight_s: float,
        period_s: float,
        num_envs: int,
        device,
    ) -> None:
        if not isfinite(weight) or weight < 0:
            raise ValueError("Flight-phase reward weight must be finite and nonnegative")
        if not isfinite(min_flight_s) or min_flight_s <= 0:
            raise ValueError("Minimum flight duration must be finite and positive")
        if not isfinite(period_s) or period_s <= 0:
            raise ValueError("Flight-phase period must be finite and positive")
        self.weight = weight
        self.period_s = period_s
        self.min_steps = max(1, round(min_flight_s / period_s))
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.longest = torch.zeros_like(self.steps)
        self.rewarded_steps = torch.zeros((), dtype=torch.long, device=device)

    def reset(self, done: torch.Tensor) -> None:
        self.steps.masked_fill_(done, 0)

    def reward(self, contact_count: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
        """Advance the airborne streak and return the per-environment reward."""
        airborne = (contact_count == 0) & moving
        self.steps.copy_(torch.where(airborne, self.steps + 1, torch.zeros_like(self.steps)))
        torch.maximum(self.longest, self.steps, out=self.longest)
        sustained = airborne & (self.steps >= self.min_steps)
        self.rewarded_steps += sustained.sum()
        return self.weight * sustained.float()

    def metrics(self) -> dict:
        return {
            "weight": self.weight,
            "min_flight_s": self.min_steps * self.period_s,
            "longest_flight_s": float(self.longest.max().item()) * self.period_s,
            "rewarded_steps": int(self.rewarded_steps.item()),
        }
