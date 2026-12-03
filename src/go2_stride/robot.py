"""Canonical Unitree Go2 joint naming, standing posture, and PD control defaults.

Coordinate and unit conventions shared across Genesis training and MuJoCo verification:
- World frame: right-handed Z-up (+X forward, +Y left, +Z up), positions in meters.
- Base orientation: unit quaternion in (w, x, y, z) order.
- Joint angles in radians, joint velocities in rad/s, actuator torques in N*m.
"""

from __future__ import annotations

GO2_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)

# Nominal standing joint angles (rad), matching the Unitree Go2 Menagerie "home" posture.
GO2_STANDING_JOINT_POS_RAD: dict[str, float] = {
    "FL_hip_joint": 0.0,
    "FL_thigh_joint": 0.9,
    "FL_calf_joint": -1.8,
    "FR_hip_joint": 0.0,
    "FR_thigh_joint": 0.9,
    "FR_calf_joint": -1.8,
    "RL_hip_joint": 0.0,
    "RL_thigh_joint": 0.9,
    "RL_calf_joint": -1.8,
    "RR_hip_joint": 0.0,
    "RR_thigh_joint": 0.9,
    "RR_calf_joint": -1.8,
}

# Nominal base pose (world frame) for initializing the standing posture above flat ground.
GO2_STANDING_BASE_POS_M: tuple[float, float, float] = (0.0, 0.0, 0.29)
GO2_STANDING_BASE_QUAT_WXYZ: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

# Default joint-space PD gains for torque-actuated Go2 models.
GO2_DEFAULT_KP_NM_PER_RAD: float = 40.0
GO2_DEFAULT_KD_NMS_PER_RAD: float = 1.0
