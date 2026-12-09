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


def exit_landing_reward(
    base_x_m: torch.Tensor,
    finish_x_m: torch.Tensor,
    mask: torch.Tensor,
    contact: torch.Tensor,
    upright: torch.Tensor,
    vertical_speed_m_s: torch.Tensor,
    window_m: float,
    max_vertical_speed_m_s: float = 0.35,
) -> torch.Tensor:
    """Reward stable four-foot contact on the final terrain platform.

    ``mask`` selects ascending crossing courses where a late fall currently
    erases an otherwise completed route. Rows outside the final ``window_m``
    keep zero reward, so flat ground, other terrains and the approach to the
    obstacle are unaffected.
    """
    near_exit = mask & (base_x_m >= finish_x_m - window_m)
    settled = (
        contact.all(dim=-1)
        & (upright >= 0.95)
        & (vertical_speed_m_s.abs() <= max_vertical_speed_m_s)
    )
    return (near_exit & settled).to(torch.float32)


def crossing_progress_gate(
    commands: torch.Tensor,
    linear_velocity: torch.Tensor,
    crossing: torch.Tensor,
    min_command_m_s: float,
    min_progress: float,
) -> torch.Tensor:
    """Zero tracking reward for parked terrain crossings.

    Environments that are not crossing, or that have no forward command above
    ``min_command_m_s``, keep full weight. A crossing environment below
    ``min_progress`` of its forward command loses the tracking reward, removing
    the payoff for standing in front of a step while keeping slow climbing at
    full weight.
    """
    forward = commands[:, 0] >= min_command_m_s
    progress = (linear_velocity[:, 0] / commands[:, 0].clamp_min(1e-6)).clamp(0, 1)
    gate = (progress >= min_progress).to(progress.dtype)
    return torch.where(crossing & forward, gate, torch.ones_like(gate))
