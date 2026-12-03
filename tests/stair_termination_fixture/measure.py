"""Measure exposure to the end of the steepest development stair in Genesis."""

import json
import sys
import tomllib
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import genesis as gs
import torch

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.terrain import TerrainCurriculumConfig
from go2_stride.interface import joint_targets_torch, world_to_base_torch
from go2_stride.mujoco.terrain import DEVELOPMENT, KINDS, terrain_course
from go2_stride.rl.policy import load_policy

FEET = ("FL", "FR", "RL", "RR")
SPEEDS_M_S = (0.34, 0.50)
STOP_S = 0.60


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def summarize(rows, case, radii, floor_end_x, native_finish_x):
    exit_samples = [row for row in rows[1:] if row["base_m"][0] >= floor_end_x]
    support = {}
    beyond_edge = {}
    for foot_index, foot in enumerate(FEET):
        radius = radii[foot_index]
        below_platform = []
        entirely_beyond = []
        for row in rows[1:]:
            center = row["feet_m"][foot_index]
            if center[0] - radius >= floor_end_x:
                entirely_beyond.append(row["time_s"])
                if center[2] - radius <= 0.03 and row["foot_force_z_n"][foot_index] > 1:
                    below_platform.append(row["time_s"])
        support[foot] = below_platform[0] if below_platform else None
        beyond_edge[foot] = entirely_beyond[0] if entirely_beyond else None
    return {
        **case,
        "spawn_base_m": rows[0]["base_m"],
        "spawn_feet_m": rows[0]["feet_m"],
        "peak_base_x_m": max(row["base_m"][0] for row in rows),
        "first_foot_beyond_platform_s": beyond_edge,
        "first_lower_support_s": support,
        "first_base_beyond_platform_s": exit_samples[0]["time_s"] if exit_samples else None,
        "steps_beyond_platform": len(exit_samples),
        "steps_with_lower_landing_seen": sum(
            1
            for row in rows[1:]
            if any(time is not None and time <= row["time_s"] for time in support.values())
        ),
        "reached_extended_finish_x": rows[-1]["base_m"][0] >= native_finish_x,
        "end_time_s": rows[-1]["time_s"],
        "end_condition": rows[-1]["end_condition"],
        "end_trigger": rows[-1]["end_trigger"],
    }


@torch.inference_mode()
def simulate(checkpoint, config_file, output, clearance_m):
    policy, control = load_policy(checkpoint)
    assert policy.config.actor_history == "none"
    config = tomllib.loads(config_file.read_text())
    environment = VelocityTrackingConfig(**config["environment"], friction_ratio=(1.0, 1.0))
    terrain = TerrainCurriculumConfig(**config["terrain"], stair_exit_clearance_m=clearance_m)
    level = len(terrain.stair_rises_m) - 1
    params = replace(DEVELOPMENT, stair_rise_m=terrain.stair_rises_m[level])
    stairs, original_goal_x = terrain_course("stairs", params, seed=1)
    platform = stairs[-1]
    platform_near_x = platform.center_m[0] - platform.half_size_m[0]
    platform_end_x = platform.center_m[0] + platform.half_size_m[0]
    platform_top_z = platform.center_m[2] + platform.half_size_m[2]
    finish_x = platform_end_x + terrain.stair_exit_clearance_m
    cases = [
        {"spawn": name, "x_m": x, "surface_z_m": z, "target_vx_m_s": speed}
        for (name, x, z), speed in product(
            (
                ("ground", 0.0, 0.0),
                ("platform-far", platform_end_x - 0.75, platform_top_z),
                ("platform-near", platform_end_x - 0.40, platform_top_z),
            ),
            SPEEDS_M_S,
        )
    ]
    num_envs = len(cases) * (terrain.flat_envs_per_group + 3)
    torch.set_num_threads(4)
    gs.init(backend=gs.cpu, seed=1)
    torch.manual_seed(1)
    try:
        env = Go2VelocityTracking(num_envs, control, environment, terrain, 1)
        policy.to(env.device)
        selected = (env.terrain.kind == KINDS.index("stairs")).nonzero().flatten()
        assert len(selected) == len(cases)
        env_indices = selected.tolist()
        env.terrain.level[selected] = level
        origin_y = env.terrain.origin_y()
        x_col, y_col, z_col = env.robot.links[env.base_idx].joints[0].qs_idx_local[:3]
        poses = env.initial_qpos.repeat(num_envs, 1)
        poses[:, y_col] += origin_y
        poses[selected, x_col] = env._tensor([case["x_m"] for case in cases])
        poses[selected, z_col] += env._tensor([case["surface_z_m"] for case in cases])
        env.robot.set_qpos(poses, zero_velocity=True)
        env.state = env._read_state()

        spheres = [
            next(geom for geom in env.robot.links[foot].geoms if geom.type == gs.GEOM_TYPE.SPHERE)
            for foot in env.feet
        ]
        radii = [float(sphere.data[0]) for sphere in spheres]

        def snapshot(*, read_contacts=True):
            state = env.state
            bases = state.base_pos[selected].clone()
            feet = torch.stack([sphere.get_pos(selected) for sphere in spheres], dim=1)
            orientation = state.base_quat[selected]
            feet_body = world_to_base_torch(orientation[:, None], feet - bases[:, None])
            gravity = world_to_base_torch(orientation, env.down)
            bases[:, 1] -= origin_y[selected]
            feet[:, :, 1] -= origin_y[selected, None]
            rows = zip(
                bases.tolist(),
                feet.tolist(),
                feet_body.tolist(),
                gravity.tolist(),
                state.joint_pos[selected].tolist(),
                strict=True,
            )
            frames = [
                {
                    "base_m": base,
                    "feet_m": feet,
                    "feet_body_m": local,
                    "gravity_body": down,
                    "measured_joint_rad": angles,
                    "joint_target_rad": None,
                    "foot_force_z_n": None,
                    "base_force_z_n": None,
                    "numerical_error": None,
                }
                for base, feet, local, down, angles in rows
            ]
            if read_contacts:
                force = env.robot.get_links_net_contact_force()[selected]
                errors = env.scene.get_error_envs_mask()[selected]
                joint_targets = sent_joint_targets.tolist()
                for i, frame in enumerate(frames):
                    frame.update(
                        foot_force_z_n=force[i, env.feet, 2].tolist(),
                        base_force_z_n=float(force[i, env.base_idx, 2]),
                        numerical_error=bool(errors[i]),
                        joint_target_rad=joint_targets[i],
                    )
            return frames

        sent_joint_targets = None
        initial = snapshot(read_contacts=False)
        for case, frame in zip(cases, initial, strict=True):
            for center, radius in zip(frame["feet_m"], radii, strict=True):
                assert center[2] - radius >= case["surface_z_m"] - 0.005
                if case["spawn"] != "ground":
                    assert center[0] - radius > platform_near_x
                    assert center[0] + radius < platform_end_x
        original_reset = env._reset
        captured = None

        def capture_before_reset(done):
            nonlocal captured
            captured = snapshot()
            original_reset(done)

        env._reset = capture_before_reset
        records = [
            [
                {
                    **frame,
                    "time_s": 0.0,
                    "target_vx_m_s": 0.0,
                    "end_condition": None,
                    "end_trigger": [],
                }
            ]
            for frame in initial
        ]
        active = [True] * len(cases)
        speeds = env._tensor([case["target_vx_m_s"] for case in cases])
        for index in range(round(environment.episode_s / control.period_s)):
            commanded = (
                torch.zeros_like(speeds) if index < round(STOP_S / control.period_s) else speeds
            )
            env.commands[selected, 0] = commanded
            env.commands[selected, 1:] = 0
            actor_input, _ = env.observations()
            action = policy(actor_input)
            sent_joint_targets = joint_targets_torch(action[selected], control)
            transition = env.step(action)
            for item, env_index in enumerate(env_indices):
                if not active[item]:
                    continue
                frame = captured[item]
                trigger = []
                if frame["gravity_body"][2] > -0.5:
                    trigger.append("tilt")
                if frame["base_force_z_n"] > 1:
                    trigger.append("base_contact")
                if frame["numerical_error"]:
                    trigger.append("numerical_error")
                assert bool(transition.fell[env_index]) == bool(trigger)
                condition = None
                if transition.fell[env_index]:
                    condition = "fall_or_numerical_error"
                elif transition.terminated[env_index]:
                    condition = "side_boundary"
                elif transition.truncated[env_index]:
                    condition = (
                        "extended_finish" if frame["base_m"][0] >= finish_x - 1e-6 else "timeout"
                    )
                records[item].append(
                    {
                        **frame,
                        "time_s": (index + 1) * control.period_s,
                        "target_vx_m_s": float(commanded[item]),
                        "end_condition": condition,
                        "end_trigger": trigger,
                    }
                )
                active[item] = condition is None
            if not any(active):
                break
        summaries = []
        for case, rows in zip(cases, records, strict=True):
            label = f"{case['spawn']}-{round(100 * case['target_vx_m_s']):03d}"
            write_json(output / f"{label}.json", rows)
            summaries.append(summarize(rows, case, radii, platform_end_x, finish_x))
        return {
            "seed": 1,
            "num_envs": num_envs,
            "control": asdict(control),
            "environment": asdict(environment),
            "terrain": asdict(terrain),
            "stair_parameters": asdict(params),
            "platform_near_x_m": platform_near_x,
            "platform_end_x_m": platform_end_x,
            "platform_top_z_m": platform_top_z,
            "original_goal_x_m": original_goal_x,
            "extended_goal_x_m": finish_x,
            "foot_radii_m": radii,
            "cases": summaries,
        }
    finally:
        gs.destroy()


def main():
    checkpoint, config, output = map(Path, sys.argv[1:4])
    clearance_m = float(sys.argv[4])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", simulate(checkpoint, config, output, clearance_m))


if __name__ == "__main__":
    main()
