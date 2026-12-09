"""Motion-only hip abduction cost for Go2 velocity tracking."""

import torch


def moving_hip_position_cost(
    hip_error_rad: torch.Tensor, commands: torch.Tensor, lateral_scale: float
) -> torch.Tensor:
    """Sum squared hip errors with a continuous relaxation for lateral motion.

    The relaxation follows the lateral share of the planar command, so a fast
    forward run with a small lateral component keeps nearly the full weight
    while a pure sideways command gets ``lateral_scale``.
    """
    movement = (commands != 0).any(dim=-1)
    vx, vy = commands[..., 0].abs(), commands[..., 1].abs()
    lateral_ratio = vy / (vx + vy + 1e-6)
    scale = 1.0 - (1.0 - lateral_scale) * lateral_ratio
    cost = hip_error_rad.square().sum(dim=-1)
    return torch.where(movement, scale * cost, 0.0)
