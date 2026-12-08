"""Test the same bounded squat commands with two action scales in MuJoCo."""

import argparse
import json
import tomllib
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from go2_stride.interface import ControlConfig, joint_targets_numpy
from go2_stride.mujoco import eval as evaluation
from go2_stride.mujoco.control import gravity_z, step_count
from go2_stride.mujoco.terrain import generate_terrain

ACTIONS = ((0.20, -0.99), (0.725, -0.99), (0.99, -0.99))


def trial(sim, feet, control, action, start):
    targets = dict(zip(control.joint_names, joint_targets_numpy(action, control), strict=True))
    nominal = dict(zip(control.joint_names, control.nominal_joint_pos_rad, strict=True))
    if start == "aligned":
        height = control.standing_height_target_m
        sim.reset_to_standing(targets, base_pos_m=(0, 0, height))
        sim.base_has_external_contact()
        ids = list(feet.values())
        sole = sim.data.geom_xpos[ids, 2] - sim.model.geom_size[ids, 0]
        pose = sim.reset_to_standing(targets, base_pos_m=(0, 0, height - float(sole.mean()) - 1e-4))
    else:
        pose = sim.reset_to_standing(nominal, base_pos_m=(0, 0, control.standing_spawn_height_m))
        for _ in range(step_count(1, control.period_s)):
            pose = sim.step_joint_targets(
                nominal,
                step_count(control.period_s, sim.dt_s),
                kp_nm_per_rad=control.kp_nm_per_rad,
                kd_nms_per_rad=control.kd_nms_per_rad,
            )
            if sim.base_has_external_contact() or gravity_z(pose) > -0.5 or not pose.is_finite:
                raise ValueError("Nominal standing prefix did not complete")
    initial_height = float(pose.base_pos_m[2])
    samples = []
    for tick in range(step_count(3, control.period_s)):
        state = sim.step_joint_targets(
            targets,
            step_count(control.period_s, sim.dt_s),
            kp_nm_per_rad=control.kp_nm_per_rad,
            kd_nms_per_rad=control.kd_nms_per_rad,
        )
        if not state.is_finite:
            raise ValueError("Nonfinite response")
        fell = sim.base_has_external_contact() or gravity_z(state) > -0.5
        motion = evaluation._motion_sample(sim, feet, state)
        support = evaluation._foot_samples(sim, feet, state.sim_time_s, None)
        samples.append(
            {
                "tick": tick + 1,
                "height_m": float(state.base_pos_m[2]),
                "fell": fell,
                "feet_in_contact": sum(point.contact for point in support),
                "nonfoot_contact": motion.nonfoot_terrain_contact,
                "joints_at_limit": motion.joints_at_limit,
            }
        )
        if fell:
            break
    last = samples[-step_count(1, control.period_s) :]
    return {
        "start": start,
        "action": action.tolist(),
        "joint_targets_rad": targets,
        "initial_height_m": initial_height,
        "steps": len(samples),
        "last_second_mean_m": mean(row["height_m"] for row in last)
        if len(samples) == 150
        else None,
        "last_second_four_foot_steps": sum(row["feet_in_contact"] == 4 for row in last),
        "nonfoot_steps": sum(row["nonfoot_contact"] for row in samples),
        "joint_limit_steps": sum(row["joints_at_limit"] > 0 for row in samples),
        "fell": samples[-1]["fell"],
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, required=True)
    args = parser.parse_args()
    recipe = args.config.read_bytes()
    control = replace(
        ControlConfig(**tomllib.loads(recipe.decode())["control"]), action_scale_rad=args.scale
    )
    scene = generate_terrain(args.output / "scene", "flat", "rough-development")
    sim = evaluation.Go2MuJoCoSim(scene_path=scene)
    feet = {name: sim.model.geom(name).id for name in ("FL", "FR", "RL", "RR")}
    trials = [
        trial(sim, feet, control, np.tile((0, thigh, calf), 4), start)
        for start in ("aligned", "standing")
        for thigh, calf in ACTIONS
    ]
    report = {
        "recipe_sha256": sha256(recipe).hexdigest(),
        "control": asdict(control),
        "trials": trials,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in trials:
        print(
            {
                key: row[key]
                for key in (
                    "start",
                    "initial_height_m",
                    "last_second_mean_m",
                    "last_second_four_foot_steps",
                    "nonfoot_steps",
                    "joint_limit_steps",
                    "fell",
                )
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
