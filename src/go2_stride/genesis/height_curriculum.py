"""Widen the sampled height commands as the policy learns to track the current band."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class HeightCommandCurriculumConfig:
    """Start near the standing target and widen by ``step_m`` once tracking is good.

    ``promotion_error_m`` is the mean absolute height error, in metres, that a window
    of ``window_updates`` training updates must stay below for the band to widen.
    """

    initial_half_width_m: float = 0.02
    initial_low_m: float | None = None
    initial_high_m: float | None = None
    step_m: float = 0.02
    promotion_error_m: float = 0.03
    window_updates: int = 10
    settle_s: float = 0.3

    def __post_init__(self) -> None:
        for name in (
            "initial_half_width_m",
            "step_m",
            "promotion_error_m",
            "settle_s",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Height command curriculum {name} must be finite and positive")
        if type(self.window_updates) is not int or self.window_updates < 1:
            raise ValueError("Height command curriculum window must be a positive update count")
        for value in (self.initial_low_m, self.initial_high_m):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError("Height command curriculum bounds must be finite and positive")


class HeightCommandCurriculum:
    """Track the sampled height band and judge one window of settled height errors.

    The band starts around the standing target. At the end of every window of
    training updates, a mean settled error below ``promotion_error_m`` widens both
    ends by one step, until they reach the control range. Steps taken shortly after
    a height command changes are left out, as the base needs time to move.
    """

    def __init__(
        self,
        config: HeightCommandCurriculumConfig,
        *,
        standing_target_m: float,
        range_m: tuple[float, float],
        num_envs: int,
        period_s: float,
        device,
    ) -> None:
        self.config = config
        self.floor_m, self.ceiling_m = (round(value, 9) for value in range_m)
        self.low_m = (
            round(config.initial_low_m, 9)
            if config.initial_low_m is not None
            else round(max(self.floor_m, standing_target_m - config.initial_half_width_m), 9)
        )
        self.high_m = (
            round(config.initial_high_m, 9)
            if config.initial_high_m is not None
            else round(min(self.ceiling_m, standing_target_m + config.initial_half_width_m), 9)
        )
        if not self.floor_m <= self.low_m <= standing_target_m <= self.high_m <= self.ceiling_m:
            raise ValueError(
                "The height command curriculum band must lie within the control range "
                "and contain the standing target"
            )
        self.since_command = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.settle_steps = max(1, round(config.settle_s / period_s))
        self._error_sum = torch.zeros((), device=device)
        self._samples = torch.zeros((), dtype=torch.long, device=device)
        self.window_error_m: float | None = None
        self.promoted = False
        self.set_update(0)

    @property
    def bounds_m(self) -> tuple[float, float]:
        return (self.low_m, self.high_m)

    def command_changed(self, mask: torch.Tensor) -> None:
        """Restart the settle window of the environments that got a new command."""
        self.since_command.masked_fill_(mask, 0)

    def record(self, error_m: torch.Tensor, active: torch.Tensor | None = None) -> None:
        """Accumulate settled errors, optionally only from the active crouch commands."""
        self.since_command += 1
        settled = self.since_command >= self.settle_steps
        if active is not None:
            settled = settled & active
        self._error_sum += error_m[settled].sum()
        self._samples += settled.sum()

    def set_update(self, completed_updates: int) -> None:
        """Judge the finished window and widen the band when its tracking is good enough."""
        self.promoted = False
        if not completed_updates or completed_updates % self.config.window_updates:
            return
        samples = int(self._samples.item())
        mean = float(self._error_sum.item()) / samples if samples else None
        self.window_error_m = mean
        if mean is not None and mean < self.config.promotion_error_m:
            bounds = (
                round(max(self.floor_m, self.low_m - self.config.step_m), 9),
                round(min(self.ceiling_m, self.high_m + self.config.step_m), 9),
            )
            self.promoted = bounds != (self.low_m, self.high_m)
            self.low_m, self.high_m = bounds
        self._error_sum.zero_()
        self._samples.zero_()

    def metrics(self) -> dict:
        return {
            "low_m": self.low_m,
            "high_m": self.high_m,
            "window_error_m": self.window_error_m,
            "promoted": self.promoted,
        }
