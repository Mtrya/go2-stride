"""Inspect height inputs along a saved policy and inside one actual CPU PPO update."""

import json
import sys
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from go2_stride.interface import OBSERVATION_SIZE, joint_targets_numpy, observation_numpy
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import KINDS, generate_terrain
from go2_stride.rl.policy import load_policy
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer

CASES = ("obstacles-0", "obstacles-longer")
GROUPS = {
    "command": slice(0, 3),
    "gyro": slice(3, 6),
    "gravity": slice(6, 9),
    "joint_offset": slice(9, 21),
    "joint_velocity": slice(21, 33),
    "previous_action": slice(33, OBSERVATION_SIZE),
    "forward_height": slice(OBSERVATION_SIZE, None),
}


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def array_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
        "rms": float(np.sqrt(np.mean(values**2))),
    }


@torch.inference_mode()
def replay(checkpoint, scene, schedule):
    policy, control = load_policy(checkpoint)
    sim = Go2MuJoCoSim(scene_path=scene, track_obstacle_contact=True)
    controller = MuJoCoPolicy(sim, policy, control)
    commands = (
        np.asarray((section.vx_m_s, section.vy_m_s, section.wz_rad_s))
        for section in schedule
        for _ in range(round(section.duration_s / control.period_s))
    )
    rows = []
    for command in commands:
        state = controller.telemetry
        observed = controller._height_sensor.measure(state)
        plane = np.full_like(observed, state.base_pos_m[2])
        relief = plane - observed
        proprioception = observation_numpy(
            command,
            state.base_quat_wxyz,
            state.base_angular_vel_rad_s,
            np.array([state.joint_pos_rad[name] for name in control.joint_names]),
            np.array([state.joint_vel_rad_s[name] for name in control.joint_names]),
            controller._previous_action,
            control,
        )
        targets = []
        for scale in (0, 1, 4):
            frame = torch.as_tensor(
                np.concatenate((proprioception, plane - scale * relief)), dtype=torch.float32
            )
            mean, _ = policy.actor_step(frame, controller._actor_state)
            targets.append(joint_targets_numpy(mean.tanh().numpy(), control))
        rows.append(
            {
                "time_s": state.sim_time_s,
                "vx_m_s": float(command[0]),
                "height_input_m": observed.tolist(),
                "flat_height_m": plane.tolist(),
                "ground_relief_m": relief.tolist(),
                "joint_rms_rad": [
                    float(np.sqrt(np.mean((target - targets[0]) ** 2))) for target in targets[1:]
                ],
            }
        )
        controller.step(command)
        if sim.first_obstacle_contact is not None:
            return rows, sim.first_obstacle_contact.sim_time_s
    raise RuntimeError(f"{checkpoint.name} did not contact {scene.parent.name}")


def replay_summary(rows):
    raw = np.asarray([row["height_input_m"] for row in rows])
    plane = np.asarray([row["flat_height_m"] for row in rows])
    relief = np.asarray([row["ground_relief_m"] for row in rows])
    targets = np.asarray([row["joint_rms_rad"] for row in rows])
    return {
        "ticks": len(rows),
        "nonflat_ticks": int(np.count_nonzero(np.any(relief > 1e-6, axis=1))),
        "raw_m": array_stats(raw),
        "flat_m": array_stats(plane[:, 0]),
        "relief_m": array_stats(relief),
        "spatial_spread_m": array_stats(np.ptp(raw, axis=1)),
        "temporal_span_by_probe_m": np.ptp(raw, axis=0).tolist(),
        "relief_temporal_span_by_probe_m": np.ptp(relief, axis=0).tolist(),
        "real_action_rms_rad": array_stats(targets[:, 0]),
        "amplified_action_rms_rad": array_stats(targets[:, 1]),
    }


def mujoco_probes(source, output, scene_root):
    schedule = [CommandSegment(**row) for row in read_json(source / "scenes/cross.json")]
    results = {}
    for case in CASES:
        info = read_json(source / "scenes" / f"{case}.json")
        scene = scene_root / case
        generate_terrain(
            scene,
            info["terrain"],
            info["split"],
            seed=info["seed"],
            parameter_overrides=info["parameters"],
        )
        for checkpoint in ("0050", "0100"):
            label = f"{checkpoint}-{case}"
            rows, cutoff = replay(source / f"policy-{checkpoint}.pt", scene / "scene.xml", schedule)
            write_json(output / f"{label}.json", rows)
            results[label] = {
                "first_contact_s": cutoff,
                "stop": replay_summary([row for row in rows if row["vx_m_s"] == 0]),
                "approach": replay_summary([row for row in rows if row["vx_m_s"] > 0]),
            }
    return results


def per_group_stats(obs, weights, gradients, change):
    sd = obs.flatten(0, 1).std(dim=0, correction=0)
    return {
        name: {
            "input_mean_by_column": obs[..., columns].mean(dim=(0, 1)).tolist(),
            "input_stdev_by_column": sd[columns].tolist(),
            "initial_weight_rms": weights[..., columns].square().mean().sqrt().item(),
            "backward_gradient_rms": [
                grad[..., columns].square().mean().sqrt().item() for grad in gradients
            ],
            "changed_weight_rms": change[..., columns].square().mean().sqrt().item(),
            "changed_weight_times_input_stdev_rms": (
                (change[..., columns] * sd[columns]).square().mean().sqrt().item()
            ),
        }
        for name, columns in GROUPS.items()
    }


def genesis_update(source, output):
    import genesis as gs

    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    policy, control = load_policy(source / "policy-0100.pt")
    config = read_json(source / "height-config.json")
    terrain_values = config["terrain"]
    terrain = TerrainCurriculumConfig(
        **{
            field.name: terrain_values[field.name]
            for field in fields(TerrainCurriculumConfig)
            if field.name in terrain_values
        }
    )
    environment = VelocityTrackingConfig(**config["environment"])
    seed = 1
    count, steps, warm_steps = 32, 24, 24
    gs.init(backend=gs.cpu, seed=seed)
    torch.manual_seed(seed)
    try:
        env = Go2VelocityTracking(
            count,
            control,
            environment,
            terrain,
            seed,
            forward_height_probes_m=policy.config.forward_height_probes_m,
        )
        policy.to(env.device)
        learner = PPO(policy, PPOConfig(**config["ppo"]))
        rollout = RolloutBuffer(steps, count, policy.config, env.device)
        state = policy.initial_actor_state((count,))
        relief_rows = []
        with torch.no_grad():
            for tick in range(warm_steps + steps):
                if tick == warm_steps:
                    rollout.initial_actor_state = state
                obs, critic = env.observations()
                relief = env.state.base_pos[:, 2:3] - obs[:, OBSERVATION_SIZE:]
                sample = learner.sample(obs, critic, state)
                transition = env.step(sample.action)
                if tick >= warm_steps:
                    rollout.add(
                        obs,
                        critic,
                        sample,
                        transition.reward,
                        policy.value(transition.next_critic_obs),
                        transition.terminated,
                        transition.truncated,
                    )
                    relief_rows.append(relief)
                state = policy.reset_actor_state(
                    sample.next_actor_state, transition.terminated | transition.truncated
                )
        layer = policy.actor.network[0]
        before = layer.weight.detach().clone()
        gradients = []
        hook = layer.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        try:
            metrics = learner.update(rollout)
        finally:
            hook.remove()
        shape = (policy.config.history_size, policy.config.actor_obs_size)
        changed = (layer.weight.detach() - before).unflatten(1, shape)
        grad_by_frame = [gradient.unflatten(1, shape) for gradient in gradients]
        relief = torch.stack(relief_rows)
        probe_sd = rollout.actor_obs[..., OBSERVATION_SIZE:].flatten(0, 1).std(dim=0, correction=0)
        standardized = relief / probe_sd.clamp_min(1e-6)
        terrain_summary = {}
        for kind_index, kind in enumerate(KINDS):
            indices = env.terrain.kind == kind_index
            selected = relief[:, indices]
            terrain_summary[kind] = {
                "samples": int(indices.sum()) * steps,
                "nonflat_samples": int((selected > 1e-6).any(dim=-1).sum()),
                "ground_relief_m": array_stats(selected.cpu().numpy()),
                "ground_relief_in_raw_input_stdev": array_stats(
                    standardized[:, indices].cpu().numpy()
                ),
            }
        torch.save(
            {
                "actor_observation": rollout.actor_obs.cpu(),
                "ground_relief": relief.cpu(),
                "terrain_kind": env.terrain.kind.cpu(),
                "first_layer_gradients": torch.stack(grad_by_frame).cpu(),
                "first_layer_parameter_change": changed.cpu(),
            },
            output / "cpu-batch.pt",
        )
        return {
            "seed": seed,
            "num_envs": count,
            "warm_steps": warm_steps,
            "rollout_steps": steps,
            "ppo_metrics": metrics,
            "number_of_gradients": len(gradients),
            "observations": per_group_stats(
                rollout.actor_obs, before.unflatten(1, shape), grad_by_frame, changed
            ),
            "terrain": terrain_summary,
        }
    finally:
        gs.destroy()


def main():
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    with TemporaryDirectory() as scenes:
        write_json(output / "mujoco-probes.json", mujoco_probes(source, output, Path(scenes)))
    write_json(output / "genesis-ppo.json", genesis_update(source, output))


if __name__ == "__main__":
    main()
