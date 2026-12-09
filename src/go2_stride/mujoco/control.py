"""Shared checkpoint control loop for fixed-sequence evaluation and live driving."""

from math import isclose

import numpy as np
import torch

from go2_stride.interface import (
    ACTION_SIZE,
    COMMAND_MIN,
    ControlConfig,
    joint_targets_numpy,
    observation_numpy,
    world_to_base_numpy,
)
from go2_stride.mujoco.height_sensor import MuJoCoHeightSensor
from go2_stride.mujoco.sim import Go2MuJoCoSim, StepTelemetry
from go2_stride.perception import scale_height_contrast
from go2_stride.rl.policy import ActorCritic


def step_count(duration_s: float, step_s: float) -> int:
    ratio = duration_s / step_s
    count = round(ratio)
    if count < 1 or not isclose(ratio, count, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{duration_s:g} s must be a positive multiple of {step_s:g} s")
    return count


def body_velocity(telemetry: StepTelemetry) -> np.ndarray:
    linear = world_to_base_numpy(telemetry.base_quat_wxyz, telemetry.base_linear_vel_world_m_s)
    return np.array((linear[0], linear[1], telemetry.base_angular_vel_rad_s[2]))


def gravity_z(telemetry: StepTelemetry) -> float:
    return float(world_to_base_numpy(telemetry.base_quat_wxyz, np.array((0.0, 0.0, -1.0)))[2])


class MuJoCoPolicy:
    """Keep the actor state and previous action across accepted control ticks."""

    def __init__(
        self,
        sim: Go2MuJoCoSim,
        policy: ActorCritic,
        control: ControlConfig,
        *,
        flat_forward_height: bool = False,
    ) -> None:
        forward_probes = policy.config.forward_height_probes_m
        if (
            policy.config.proprioceptive_size != control.proprioceptive_size
            or policy.config.action_size != ACTION_SIZE
        ):
            raise ValueError(
                "Checkpoint actor dimensions must match the Go2 observation and action"
            )
        self.sim = sim
        self.policy = policy
        if flat_forward_height and not forward_probes:
            raise ValueError("A flat preview requires a checkpoint with forward height probes")
        self._flat_forward_height = flat_forward_height
        offsets = ((0.0, 0.0),) if flat_forward_height else forward_probes
        self._height_sensor = MuJoCoHeightSensor(sim, offsets) if offsets else None
        self.period_s = control.period_s
        self._control = control
        self._substeps = step_count(control.period_s, sim.dt_s)
        self._parameter = next(policy.parameters())
        self.command_max = np.asarray(control.command_max)
        self._previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self.last_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self._nominal_targets = dict(
            zip(control.joint_names, control.nominal_joint_pos_rad, strict=True)
        )
        self.telemetry = self.reset()

    def reset(self, base_pos_m: tuple[float, float, float] | None = None) -> StepTelemetry:
        self._previous_action.fill(0)
        self.last_action.fill(0)
        self._actor_state = self.policy.initial_actor_state()
        self.command = np.zeros(3)
        self.target_base_height_m = self._control.standing_height_target_m
        self._ticks = 0
        self.telemetry = self.sim.reset_to_standing(
            self._nominal_targets,
            base_pos_m=self._control.standing_spawn_pos_m if base_pos_m is None else base_pos_m,
        )
        return self.telemetry

    @torch.inference_mode()
    def step(
        self, requested_command: np.ndarray, *, target_base_height_m: float | None = None
    ) -> StepTelemetry:
        command = np.asarray(requested_command, dtype=np.float64)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Expected three finite velocity command components")
        self.command = np.clip(command, COMMAND_MIN, self.command_max)
        control = self._control
        if target_base_height_m is not None:
            bounds = control.base_height_range_m
            if bounds is None:
                raise ValueError("This checkpoint does not accept a base height command")
            if (
                not np.isfinite(target_base_height_m)
                or not bounds[0] <= target_base_height_m <= bounds[1]
            ):
                raise ValueError(f"Base height command must be within {bounds} m")
        self.target_base_height_m = (
            control.standing_height_target_m
            if target_base_height_m is None
            else target_base_height_m
        )
        state = self.telemetry
        observation = observation_numpy(
            self.command,
            state.base_quat_wxyz,
            state.base_angular_vel_rad_s,
            np.array([state.joint_pos_rad[name] for name in control.joint_names]),
            np.array([state.joint_vel_rad_s[name] for name in control.joint_names]),
            self._previous_action,
            control,
            self.target_base_height_m,
        )
        if self._height_sensor is not None:
            heights = self._height_sensor.measure(state)
            if self._flat_forward_height:
                heights = np.repeat(heights, len(self.policy.config.forward_height_probes_m))
            else:
                heights = scale_height_contrast(
                    heights, self.policy.config.forward_height_contrast_scale
                )
            observation = np.concatenate((observation, heights))
        tensor = torch.as_tensor(
            observation,
            dtype=self._parameter.dtype,
            device=self._parameter.device,
        )
        mean, next_actor_state = self.policy.actor_step(tensor, self._actor_state)
        action = mean.tanh().cpu().numpy()
        if not np.isfinite(action).all():
            raise FloatingPointError("Policy produced a non-finite action")
        self.last_action = action
        self.telemetry = self.sim.step_joint_targets(
            dict(zip(control.joint_names, joint_targets_numpy(action, control), strict=True)),
            n_substeps=self._substeps,
            kp_nm_per_rad=control.kp_nm_per_rad,
            kd_nms_per_rad=control.kd_nms_per_rad,
        )
        self._ticks += 1
        expected_time_s = self._ticks * self.period_s
        if not self.telemetry.is_finite or not isclose(
            self.telemetry.sim_time_s,
            expected_time_s,
            rel_tol=0,
            abs_tol=1e-7,
        ):
            raise FloatingPointError("MuJoCo state became unstable during the control step")
        self._previous_action = action
        self._actor_state = next_actor_state
        return self.telemetry
