"""Tensor operations for terrain-specific Genesis rewards."""

import torch


def climb_terrain_mask(
    kinds: torch.Tensor, kind_names: tuple[str, ...], *, include_rough: bool
) -> torch.Tensor:
    relaxed_kinds = (
        ("stairs", "obstacles", "rough", "rubble") if include_rough else ("stairs", "obstacles")
    )
    by_kind = torch.tensor(
        [name in relaxed_kinds for name in kind_names],
        device=kinds.device,
        dtype=torch.bool,
    )
    return by_kind[kinds]


def climb_posture_scales(
    mask: torch.Tensor, scales: tuple[float, float, float]
) -> torch.Tensor | None:
    if scales == (1.0, 1.0, 1.0):
        return None
    weights = torch.tensor(scales, device=mask.device, dtype=torch.float32)
    return torch.where(mask[:, None], weights, 1.0)


def feet_stumble_mask(foot_force: torch.Tensor) -> torch.Tensor:
    horizontal = torch.linalg.vector_norm(foot_force[..., :2], dim=-1)
    return (horizontal > 4.0 * foot_force[..., 2].abs()).any(dim=-1)

def crossing_progress_gate(
    commands: torch.Tensor,
    linear_velocity: torch.Tensor,
    crossing: torch.Tensor,
    min_command_m_s: float,
) -> torch.Tensor:
    """Scale tracking reward by achieved forward speed while crossing terrain.

    Environments that are not crossing, or that have no forward command above
    ``min_command_m_s``, keep full weight. A parked crossing environment drops
    to zero, removing the reward for standing in front of a step.
    """
    forward = commands[:, 0] >= min_command_m_s
    progress = (linear_velocity[:, 0] / commands[:, 0].clamp_min(1e-6)).clamp(0, 1)
    return torch.where(crossing & forward, progress, torch.ones_like(progress))
