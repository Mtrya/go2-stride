"""Left/right reflection for the Go2 proprioceptive actor."""

import torch

from go2_stride.interface import ACTION_SIZE

_OPPOSITE_JOINTS = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
_JOINT_SIGNS = (-1, 1, 1) * 4
_BODY_SIGNS = (1, -1, -1, -1, 1, -1, 1, -1, 1)  # command, gyro, gravity


def reflect_joints(values: torch.Tensor) -> torch.Tensor:
    """Swap left and right joints and reverse the hip coordinates."""
    return values[..., _OPPOSITE_JOINTS] * values.new_tensor(_JOINT_SIGNS)


def reflect_observations(observations: torch.Tensor) -> torch.Tensor:
    """Reflect commands and proprioception through the longitudinal plane."""
    body = observations[..., :9]
    joints = observations[..., 9:].unflatten(-1, (3, ACTION_SIZE))
    return torch.cat(
        (body * body.new_tensor(_BODY_SIGNS), reflect_joints(joints).flatten(-2)), dim=-1
    )
