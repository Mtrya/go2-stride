"""Go2 Stride: Unitree Go2 locomotion training and MuJoCo sim2sim verification."""

from go2_stride.robot import (
    GO2_DEFAULT_KD_NMS_PER_RAD,
    GO2_DEFAULT_KP_NM_PER_RAD,
    GO2_JOINT_NAMES,
    GO2_STANDING_BASE_POS_M,
    GO2_STANDING_BASE_QUAT_WXYZ,
    GO2_STANDING_JOINT_POS_RAD,
)

__all__ = [
    "GO2_DEFAULT_KD_NMS_PER_RAD",
    "GO2_DEFAULT_KP_NM_PER_RAD",
    "GO2_JOINT_NAMES",
    "GO2_STANDING_BASE_POS_M",
    "GO2_STANDING_BASE_QUAT_WXYZ",
    "GO2_STANDING_JOINT_POS_RAD",
]
