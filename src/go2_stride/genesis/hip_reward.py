"""Motion-only hip abduction cost for Go2 velocity tracking."""

import torch


def moving_hip_position_cost(
    hip_error_rad: torch.Tensor, commands: torch.Tensor, lateral_scale: float
) -> torch.Tensor:
    """Sum squared hip errors with reduced weight for lateral commands."""
    movement = (commands != 0).any(dim=-1)
    lateral = commands[..., 1] != 0
    cost = hip_error_rad.square().sum(dim=-1)
    return torch.where(movement, torch.where(lateral, lateral_scale * cost, cost), 0.0)
