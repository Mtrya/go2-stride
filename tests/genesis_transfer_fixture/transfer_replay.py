"""Compare fixed-checkpoint flat replays between the training and deployment simulators."""

import genesis as gs
import numpy as np
import torch

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.interface import (
    joint_targets_numpy,
    joint_targets_torch,
    observation_numpy,
    world_to_base_torch,
)
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity, gravity_z, step_count
from go2_stride.mujoco.eval import _foot_samples
from go2_stride.mujoco.sim import Go2MuJoCoSim

COMMANDS = ((0, 0, 0), (0.5, 0, 0), (-0.5, 0, 0), (0, 0.25, 0), (0, -0.25, 0))
CASES = ("zero", "forward", "backward", "left", "right", "nominal")


def schedule(control):
    ticks = step_count(8, control.period_s)
    begin, end = step_count(1, control.period_s), step_count(7, control.period_s)
    commands = np.zeros((ticks, len(CASES), 3), np.float32)
    commands[begin:end, : len(COMMANDS)] = COMMANDS
    return commands


def genesis_replay(policy, control, target_override=None):
    commands = torch.from_numpy(schedule(control))
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    torch.manual_seed(1)
    try:
        config = VelocityTrackingConfig(friction_ratio=(1.0, 1.0))
        env = Go2VelocityTracking(len(CASES), control, config)
        original_reset = env._reset
        rows = [[] for _ in CASES]
        alive = torch.ones(len(CASES), dtype=torch.bool)
        first_observations = None

        def step_reset(done):
            nonlocal gravity, torso_force, base_m, velocity, joint_pos, joint_vel, foot_contact
            state = env.state
            gravity = world_to_base_torch(state.base_quat, env.down)[:, 2].tolist()
            force = env.robot.get_links_net_contact_force()
            torso_force = force[:, env.base_idx, 2].tolist()
            foot_contact = (force[:, env.feet, 2] > 1.0).tolist()
            base_m = state.base_pos.tolist()
            velocity = torch.cat(
                (state.base_velocity[:, :2], state.base_omega[:, 2:3]), dim=1
            ).tolist()
            joint_pos = state.joint_pos.tolist()
            joint_vel = state.joint_vel.tolist()
            original_reset(done)

        env._reset = step_reset
        gravity = torso_force = base_m = velocity = joint_pos = joint_vel = foot_contact = None
        for tick, command in enumerate(commands):
            env.commands.copy_(command)
            observations, _ = env.observations()
            if first_observations is None:
                first_observations = observations[0].tolist()
            actions = policy(observations)
            observations = observations.tolist()
            actions[-1].zero_()
            if target_override is not None:
                if tick >= len(target_override):
                    break
                target = actions.new_tensor(target_override[tick])
                actions[0] = (target - actions.new_tensor(control.nominal_joint_pos_rad)) / (
                    control.action_scale_rad
                )
            targets = joint_targets_torch(actions, control).tolist()
            transition = env.step(actions)
            for i in alive.nonzero().flatten().tolist():
                finite = np.isfinite(base_m[i]).all() and np.isfinite(joint_pos[i]).all()
                reason = None
                if transition.terminated[i]:
                    if not finite or (gravity[i] <= -0.5 and torso_force[i] <= 1):
                        reason = "numerical"
                    elif torso_force[i] > 1:
                        reason = "torso"
                    else:
                        reason = "tilt"
                rows[i].append(
                    {
                        "time_s": (tick + 1) * control.period_s,
                        "base_m": base_m[i],
                        "velocity": velocity[i],
                        "gravity_z": gravity[i],
                        "joint_pos_rad": joint_pos[i],
                        "joint_vel_rad_s": joint_vel[i],
                        "targets_rad": targets[i],
                        "foot_contact": foot_contact[i],
                        "observation": observations[i],
                        "failure": reason,
                    }
                )
            alive &= ~transition.terminated
            if target_override is not None and not alive[0]:
                break
        return dict(zip(CASES, rows, strict=True)), first_observations
    finally:
        gs.destroy()


def mujoco_replay(policy, control, target_override=None):
    commands = schedule(control)
    sim = Go2MuJoCoSim()
    driver = MuJoCoPolicy(sim, policy, control)
    foot_geoms = {name: sim.model.geom(name).id for name in ("FL", "FR", "RL", "RR")}
    if target_override is not None:
        commands = commands[: len(target_override), :1]
    rows = {}
    first_observations = None
    for label, sequence in zip(
        CASES[: commands.shape[1]], commands.transpose(1, 0, 2), strict=True
    ):
        state = driver.reset()
        case = []
        for tick, cmd in enumerate(sequence):
            inputs = observation_numpy(
                cmd.astype(np.float64),
                state.base_quat_wxyz,
                state.base_angular_vel_rad_s,
                np.array([state.joint_pos_rad[name] for name in control.joint_names]),
                np.array([state.joint_vel_rad_s[name] for name in control.joint_names]),
                driver._previous_action,
                control,
            )
            if first_observations is None:
                first_observations = inputs.tolist()
            if target_override is not None or label == "nominal":
                targets = (
                    target_override[tick]
                    if target_override is not None
                    else control.nominal_joint_pos_rad
                )
                state = sim.step_joint_targets(
                    dict(zip(control.joint_names, targets, strict=True)),
                    n_substeps=step_count(control.period_s, sim.dt_s),
                    kp_nm_per_rad=control.kp_nm_per_rad,
                    kd_nms_per_rad=control.kd_nms_per_rad,
                )
            else:
                state = driver.step(cmd)
                targets = joint_targets_numpy(driver._previous_action, control).tolist()
            gravity = gravity_z(state)
            if not state.is_finite:
                reason = "numerical"
            elif sim.base_has_external_contact():
                reason = "torso"
            elif gravity > -0.5:
                reason = "tilt"
            else:
                reason = None
            case.append(
                {
                    "time_s": state.sim_time_s,
                    "base_m": state.base_pos_m.tolist(),
                    "velocity": body_velocity(state).tolist(),
                    "gravity_z": gravity,
                    "joint_pos_rad": [state.joint_pos_rad[name] for name in control.joint_names],
                    "joint_vel_rad_s": [
                        state.joint_vel_rad_s[name] for name in control.joint_names
                    ],
                    "targets_rad": targets,
                    "foot_contact": [
                        foot.contact for foot in _foot_samples(sim, foot_geoms, state.sim_time_s)
                    ],
                    "observation": inputs.tolist(),
                    "failure": reason,
                }
            )
            if reason is not None:
                break
        rows[label] = case
    return rows, first_observations
