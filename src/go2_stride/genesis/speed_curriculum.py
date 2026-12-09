"""Raise the forward command frontier as the policy tracks the top speed band."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class ForwardSpeedCurriculumConfig:
    """Start at ``initial_m_s`` and raise the frontier while the top band tracks well.

    A window of ``window_updates`` training updates is promoted when the forward
    RMSE of the current top speed band is below ``promotion_rmse_m_s`` or improves
    by ``improvement_fraction`` relative to the previous window. Samples taken
    shortly after a command change, on terrain, or away from the nominal height
    are ignored so the curriculum measures flat-ground speed tracking.
    """

    initial_m_s: float = 2.0
    step_m_s: float = 0.2
    max_m_s: float | None = None
    top_band_m_s: float = 0.4
    promotion_rmse_m_s: float = 0.30
    improvement_fraction: float = 0.10
    window_updates: int = 10
    settle_s: float = 0.6

    def __post_init__(self) -> None:
        for name in (
            "initial_m_s",
            "step_m_s",
            "top_band_m_s",
            "promotion_rmse_m_s",
            "settle_s",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Forward speed curriculum {name} must be finite and positive")
        if not 0 < self.improvement_fraction < 1:
            raise ValueError("Forward speed curriculum improvement fraction must be within (0, 1)")
        if type(self.window_updates) is not int or self.window_updates < 1:
            raise ValueError("Forward speed curriculum window must be a positive update count")
        if self.max_m_s is not None and (not isfinite(self.max_m_s) or self.max_m_s <= 0):
            raise ValueError("Forward speed curriculum maximum must be finite and positive")


class ForwardSpeedCurriculum:
    """Track flat-ground forward errors in the top band and widen the command range."""

    def __init__(
        self,
        config: ForwardSpeedCurriculumConfig,
        *,
        ceiling_m_s: float,
        num_envs: int,
        period_s: float,
        device,
    ) -> None:
        self.config = config
        self.ceiling_m_s = round(
            min(ceiling_m_s, config.max_m_s) if config.max_m_s is not None else ceiling_m_s,
            9,
        )
        self.high_m_s = round(config.initial_m_s, 9)
        if not self.high_m_s <= self.ceiling_m_s:
            raise ValueError("The forward speed curriculum must start at or below its ceiling")
        self.since_command = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.settle_steps = max(1, round(config.settle_s / period_s))
        self._error_sq_sum = torch.zeros((), device=device)
        self._samples = torch.zeros((), dtype=torch.long, device=device)
        self.previous_window_rmse_m_s: float | None = None
        self.window_rmse_m_s: float | None = None
        self.promoted = False

    def command_changed(self, mask: torch.Tensor) -> None:
        """Restart the settle window of the environments that got a new command."""
        self.since_command.masked_fill_(mask, 0)

    def record(
        self, commands: torch.Tensor, forward_velocity: torch.Tensor, active: torch.Tensor
    ) -> None:
        """Accumulate settled forward errors from the current top speed band."""
        self.since_command += 1
        settled = self.since_command >= self.settle_steps
        band = (commands > 0) & (commands >= self.high_m_s - self.config.top_band_m_s)
        mask = settled & active & band
        error = forward_velocity - commands
        self._error_sq_sum += error[mask].square().sum()
        self._samples += mask.sum()

    def set_update(self, completed_updates: int) -> None:
        """Judge the finished window and raise the frontier when tracking justifies it."""
        self.promoted = False
        if not completed_updates or completed_updates % self.config.window_updates:
            return
        samples = int(self._samples.item())
        rmse = float((self._error_sq_sum / samples).sqrt().item()) if samples else None
        if rmse is not None:
            self.previous_window_rmse_m_s = self.window_rmse_m_s
            self.window_rmse_m_s = rmse
        improving = (
            rmse is not None
            and self.previous_window_rmse_m_s is not None
            and rmse <= self.previous_window_rmse_m_s * (1 - self.config.improvement_fraction)
        )
        if (
            rmse is not None
            and self.high_m_s < self.ceiling_m_s
            and (rmse < self.config.promotion_rmse_m_s or improving)
        ):
            self.high_m_s = round(min(self.ceiling_m_s, self.high_m_s + self.config.step_m_s), 9)
            self.promoted = True
        self._error_sq_sum.zero_()
        self._samples.zero_()

    def metrics(self) -> dict:
        return {
            "high_m_s": self.high_m_s,
            "ceiling_m_s": self.ceiling_m_s,
            "window_rmse_m_s": self.window_rmse_m_s,
            "previous_window_rmse_m_s": self.previous_window_rmse_m_s,
            "promoted": self.promoted,
        }
