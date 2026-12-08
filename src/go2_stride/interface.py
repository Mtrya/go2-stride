"""Shared proprioception and joint targets for Genesis and MuJoCo."""

from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar

import numpy as np
import torch

from go2_stride.robot import (
    GO2_DEFAULT_KD_NMS_PER_RAD,
    GO2_DEFAULT_KP_NM_PER_RAD,
    GO2_JOINT_NAMES,
    GO2_STANDING_BASE_POS_M,
    GO2_STANDING_JOINT_POS_RAD,
)

ACTION_SIZE = len(GO2_JOINT_NAMES)
OBSERVATION_SIZE = 3 * 3 + 3 * ACTION_SIZE
STANDING_HEIGHT_TARGET_M = 0.27

# Forward, left, and turn about base +Z. All three axes can be commanded together.
COMMAND_LIMITS = (1.0, 0.5, 1.5)  # m/s, m/s, rad/s
COMMAND_MIN = tuple(-limit for limit in COMMAND_LIMITS)


@dataclass(frozen=True)
class ObservationScales:
    command: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ang_vel: float = 1.0
    dof_pos: float = 1.0
    dof_vel: float = 1.0
    lin_vel: float = 1.0

    def __post_init__(self) -> None:
        command = tuple(self.command)
        if len(command) != len(COMMAND_LIMITS):
            raise ValueError("Expected an observation scale for each command axis")
        for scale in (*command, self.ang_vel, self.dof_pos, self.dof_vel, self.lin_vel):
            if not isfinite(scale) or scale <= 0:
                raise ValueError("Observation scales must be finite and positive")
        object.__setattr__(self, "command", command)


@dataclass(frozen=True)
class ControlConfig:
    nominal_joint_pos_rad: tuple[float, ...] = tuple(
        GO2_STANDING_JOINT_POS_RAD[name] for name in GO2_JOINT_NAMES
    )
    action_scale_rad: float = 0.25
    kp_nm_per_rad: float = GO2_DEFAULT_KP_NM_PER_RAD
    kd_nms_per_rad: float = GO2_DEFAULT_KD_NMS_PER_RAD
    period_s: float = 0.02
    observation_scales: ObservationScales = field(default_factory=ObservationScales)
    forward_speed_limit_m_s: float = COMMAND_LIMITS[0]
    base_height_range_m: tuple[float, float] | None = None
    standing_height_target_m: float = STANDING_HEIGHT_TARGET_M
    standing_spawn_height_m: float = GO2_STANDING_BASE_POS_M[2]
    joint_names: ClassVar[tuple[str, ...]] = GO2_JOINT_NAMES

    def __post_init__(self) -> None:
        if isinstance(self.observation_scales, dict):
            scales = ObservationScales(**self.observation_scales)
            object.__setattr__(self, "observation_scales", scales)
        nominal = tuple(self.nominal_joint_pos_rad)
        if len(nominal) != ACTION_SIZE or not all(map(isfinite, nominal)):
            raise ValueError(f"Expected {ACTION_SIZE} finite nominal joint angles")
        object.__setattr__(self, "nominal_joint_pos_rad", nominal)
        for name in ("action_scale_rad", "period_s"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not isfinite(self.forward_speed_limit_m_s)
            or self.forward_speed_limit_m_s < COMMAND_LIMITS[0]
        ):
            raise ValueError(
                f"Forward speed limit must be finite and at least {COMMAND_LIMITS[0]} m/s"
            )

        for name in ("kp_nm_per_rad", "kd_nms_per_rad"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

        for name in ("standing_height_target_m", "standing_spawn_height_m"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.base_height_range_m is not None:
            low, high = self.base_height_range_m
            if not 0 < low < self.standing_height_target_m <= high or not isfinite(high):
                raise ValueError("Height range must include crouching and the standing target")
            object.__setattr__(self, "base_height_range_m", (low, high))

    @property
    def standing_spawn_pos_m(self) -> tuple[float, float, float]:
        return (*GO2_STANDING_BASE_POS_M[:2], self.standing_spawn_height_m)

    @property
    def command_max(self) -> tuple[float, float, float]:
        return (self.forward_speed_limit_m_s, *COMMAND_LIMITS[1:])

    @property
    def proprioceptive_size(self) -> int:
        return OBSERVATION_SIZE + int(self.base_height_range_m is not None)


def _world_to_base(quat_wxyz, vector_world, cross):
    # For a unit quaternion, the inverse rotation uses the negated vector part.
    imag = -quat_wxyz[..., 1:]
    twice_cross = 2 * cross(imag, vector_world)
    return vector_world + quat_wxyz[..., :1] * twice_cross + cross(imag, twice_cross)


def world_to_base_numpy(quat_wxyz: np.ndarray, vector_world: np.ndarray) -> np.ndarray:
    """Rotate a world vector into the base frame using a unit wxyz quaternion."""
    return _world_to_base(quat_wxyz, vector_world, np.cross)


def world_to_base_torch(quat_wxyz: torch.Tensor, vector_world: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors into base frames with broadcastable batch dimensions."""

    def cross(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.linalg.cross(*torch.broadcast_tensors(left, right), dim=-1)

    return _world_to_base(quat_wxyz, vector_world, cross)


def observation_numpy(
    command: np.ndarray,
    base_quat_wxyz: np.ndarray,
    base_angular_vel_rad_s: np.ndarray,
    joint_pos_rad: np.ndarray,
    joint_vel_rad_s: np.ndarray,
    previous_action: np.ndarray,
    control: ControlConfig,
    target_base_height_m: np.ndarray | float | None = None,
) -> np.ndarray:
    """Pack command, base gyro, projected gravity, joint offsets, velocities, and action."""
    low = np.asarray(COMMAND_MIN, dtype=command.dtype)
    high = np.asarray(control.command_max, dtype=command.dtype)
    gravity = world_to_base_numpy(base_quat_wxyz, np.asarray((0, 0, -1), base_quat_wxyz.dtype))
    nominal = np.asarray(control.nominal_joint_pos_rad, dtype=joint_pos_rad.dtype)
    scales = control.observation_scales
    height = ()
    if control.base_height_range_m is not None:
        if target_base_height_m is None:
            target_base_height_m = control.standing_height_target_m
        target = np.broadcast_to(
            np.asarray(target_base_height_m, dtype=command.dtype), command.shape[:-1]
        )
        height = (np.clip(target, *control.base_height_range_m)[..., None],)
    return np.concatenate(
        (
            np.clip(command, low, high) * np.asarray(scales.command, dtype=command.dtype),
            base_angular_vel_rad_s * scales.ang_vel,
            gravity,
            (joint_pos_rad - nominal) * scales.dof_pos,
            joint_vel_rad_s * scales.dof_vel,
            previous_action,
            *height,
        ),
        axis=-1,
    )


def observation_torch(
    command: torch.Tensor,
    base_quat_wxyz: torch.Tensor,
    base_angular_vel_rad_s: torch.Tensor,
    joint_pos_rad: torch.Tensor,
    joint_vel_rad_s: torch.Tensor,
    previous_action: torch.Tensor,
    control: ControlConfig,
    target_base_height_m: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Pack the same fields as observation_numpy, on the training device."""
    low = command.new_tensor(COMMAND_MIN)
    high = command.new_tensor(control.command_max)
    gravity = world_to_base_torch(base_quat_wxyz, base_quat_wxyz.new_tensor((0, 0, -1)))
    scales = control.observation_scales
    height = ()
    if control.base_height_range_m is not None:
        if target_base_height_m is None:
            target_base_height_m = control.standing_height_target_m
        target = torch.as_tensor(target_base_height_m, dtype=command.dtype, device=command.device)
        target = target.broadcast_to(command.shape[:-1])
        height = (target.clamp(*control.base_height_range_m).unsqueeze(-1),)
    return torch.cat(
        (
            command.clamp(low, high) * command.new_tensor(scales.command),
            base_angular_vel_rad_s * scales.ang_vel,
            gravity,
            (joint_pos_rad - joint_pos_rad.new_tensor(control.nominal_joint_pos_rad))
            * scales.dof_pos,
            joint_vel_rad_s * scales.dof_vel,
            previous_action,
            *height,
        ),
        dim=-1,
    )


def joint_targets_numpy(action: np.ndarray, control: ControlConfig) -> np.ndarray:
    nominal = np.asarray(control.nominal_joint_pos_rad, dtype=action.dtype)
    return nominal + control.action_scale_rad * np.clip(action, -1.0, 1.0)


def joint_targets_torch(action: torch.Tensor, control: ControlConfig) -> torch.Tensor:
    nominal = action.new_tensor(control.nominal_joint_pos_rad)
    return nominal + control.action_scale_rad * action.clamp(-1.0, 1.0)
