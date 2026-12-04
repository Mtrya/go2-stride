"""Compare fixed-checkpoint flat replays between the training and deployment simulators."""

import argparse
import json
from pathlib import Path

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
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import load_policy

COMMANDS = ((0, 0, 0), (0.5, 0, 0), (-0.5, 0, 0), (0, 0.25, 0), (0, -0.25, 0))
CASES = ("zero", "forward", "backward", "left", "right", "nominal")
STEPS = (100, 150, 200)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def schedule(control):
    ticks = step_count(8, control.period_s)
    begin, end = step_count(1, control.period_s), step_count(7, control.period_s)
    commands = np.zeros((ticks, len(CASES), 3), np.float32)
    commands[begin:end, : len(COMMANDS)] = COMMANDS
    return commands


def command_response(policy, control, observations):
    commands = observations.new_tensor(COMMANDS) * observations.new_tensor(
        control.observation_scales.command
    )
    variants = observations.unsqueeze(-2).expand(*observations.shape[:-1], len(COMMANDS), -1)
    variants = variants.clone()
    variants[..., :3] = commands
    targets = joint_targets_torch(policy(variants), control)
    delta = targets[..., 1:, :] - targets[..., :1, :]
    return delta.square().mean(dim=-1).sqrt().tolist()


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
            nonlocal gravity, torso_force, base_m, velocity, joint_pos, joint_vel
            state = env.state
            gravity = world_to_base_torch(state.base_quat, env.down)[:, 2].tolist()
            torso_force = env.robot.get_links_net_contact_force()[:, env.base_idx, 2].tolist()
            base_m = state.base_pos.tolist()
            velocity = torch.cat(
                (state.base_velocity[:, :2], state.base_omega[:, 2:3]), dim=1
            ).tolist()
            joint_pos = state.joint_pos.tolist()
            joint_vel = state.joint_vel.tolist()
            original_reset(done)

        env._reset = step_reset
        gravity = torso_force = base_m = velocity = joint_pos = joint_vel = None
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
                    "observation": inputs.tolist(),
                    "failure": reason,
                }
            )
            if reason is not None:
                break
        rows[label] = case
    return rows, first_observations


def summarize(policy, control, rows):
    tail_start = step_count(4, control.period_s)
    tail_end = step_count(7, control.period_s)
    late = rows[tail_start:tail_end]
    response = command_response(policy, control, torch.tensor([row["observation"] for row in rows]))
    return {
        "end_s": rows[-1]["time_s"],
        "failure": rows[-1]["failure"],
        "base_end_z_m": rows[-1]["base_m"][2],
        "base_min_z_m": min(row["base_m"][2] for row in rows),
        "motion_velocity_median": np.median([row["velocity"] for row in late], axis=0).tolist()
        if late
        else None,
        "initial_command_target_delta_rms_rad": response[0],
        "motion_command_target_delta_rms_rad": np.median(
            response[tail_start:tail_end], axis=0
        ).tolist()
        if late
        else None,
        "zero_start_target_error_rms_rad": float(
            np.sqrt(
                np.mean((np.array(rows[0]["targets_rad"]) - control.nominal_joint_pos_rad) ** 2)
            )
        ),
    }


@torch.no_grad()
def replay(weight_dir, output):
    torch.set_num_threads(4)
    output.mkdir()
    summary = {}
    for step in STEPS:
        label = f"policy-{step:04d}"
        policy, control = load_policy(weight_dir / f"{label}.pt")
        assert policy.config.actor_history == "none" and not policy.config.normalize_observations
        genesis, init_genesis = genesis_replay(policy, control)
        mujoco, init_mujoco = mujoco_replay(policy, control)
        first_difference = float(np.max(np.abs(np.array(init_genesis) - init_mujoco)))
        assert first_difference < 1e-6
        result = {"initial_observation_max_difference": first_difference}
        for simulator, cases in (("genesis", genesis), ("mujoco", mujoco)):
            result[simulator] = {}
            for case, rows in cases.items():
                write_json(output / f"{label}-{simulator}-{case}.json", rows)
                result[simulator][case] = summarize(policy, control, rows)
        if step == 200:
            pair = {}
            for name, source, other_replay in (
                ("from-mujoco", mujoco["zero"], genesis_replay),
                ("from-genesis", genesis["zero"], mujoco_replay),
            ):
                targets = [
                    row["targets_rad"] for row in source[: step_count(0.6, control.period_s)]
                ]
                other, _ = other_replay(policy, control, target_override=targets)
                matched = other["zero"]
                write_json(output / f"{label}-{name}-fixed-targets.json", matched)
                common = list(zip(source, matched))
                pair[name] = {
                    "shared_ticks": len(common),
                    "last_base_height_difference_m": (
                        common[-1][1]["base_m"][2] - common[-1][0]["base_m"][2]
                    ),
                    "max_target_difference_rad": max(
                        float(np.max(np.abs(np.array(left["targets_rad"]) - right["targets_rad"])))
                        for left, right in common
                    ),
                    "recipient": summarize(policy, control, matched),
                }
            result["fixed_targets"] = pair
        summary[label] = result
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weight_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.weight_dir, args.output)
