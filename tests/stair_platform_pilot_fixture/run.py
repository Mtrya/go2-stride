"""Run the matched Genesis training and fixed development replays."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from go2_stride.genesis import env, train
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity, gravity_z, step_count
from go2_stride.mujoco.eval import _foot_samples
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import DEVELOPMENT, generate_terrain, terrain_course
from go2_stride.rl.policy import load_policy
from go2_stride.robot import GO2_STANDING_BASE_POS_M

FEET = ("FL", "FR", "RL", "RR")
PLATFORM = terrain_course("stairs", DEVELOPMENT, seed=1)[0][-1]
EDGE_X_M = PLATFORM.center_m[0] + PLATFORM.half_size_m[0]
HEIGHT_M = PLATFORM.center_m[2] + PLATFORM.half_size_m[2]
FINISH_X_M = EDGE_X_M + 0.75


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def observe_platform(environment, output):
    terrain = environment.terrain
    indices = terrain.platform_indices
    if not indices.numel():
        return
    assert indices.numel() == 2
    assert (terrain.level[indices] == 2).all()
    assert terrain.metrics()["level_counts"] == [[24, 0, 0], [8, 0, 0], [6, 0, 0], [8, 0, 0]]
    positions = environment.state.base_pos[indices]
    assert torch.allclose(positions[:, 0], torch.full((2,), EDGE_X_M - 0.75))
    assert torch.allclose(positions[:, 2], torch.full((2,), GO2_STANDING_BASE_POS_M[2] + HEIGHT_M))
    spheres = [
        next(
            geom for geom in environment.robot.links[foot].geoms if geom.type == gs.GEOM_TYPE.SPHERE
        )
        for foot in environment.feet
    ]
    radii = torch.tensor([sphere.data[0] for sphere in spheres])
    seen = torch.zeros(len(indices), len(spheres), dtype=torch.bool)
    ticks = torch.zeros(len(indices), dtype=torch.long)
    first_ticks = torch.zeros_like(seen, dtype=torch.long)
    results = []
    original_reset = environment._reset

    def track_reset(done):
        centers = torch.stack([sphere.get_pos(indices) for sphere in spheres], dim=1)
        force = environment.robot.get_links_net_contact_force()[indices][:, environment.feet, 2]
        support = (
            (centers[..., 0] - radii >= EDGE_X_M) & (centers[..., 2] - radii <= 0.03) & (force > 1)
        )
        ticks.add_(1)
        first_ticks.copy_(torch.where(support & ~seen, ticks[:, None], first_ticks))
        seen.logical_or_(support)
        ended = done[indices]
        for slot in ended.nonzero(as_tuple=True)[0].tolist():
            env_idx = indices[slot]
            results.append(
                {
                    "slot": env_idx.item(),
                    "steps": ticks[slot].item(),
                    "first_support_steps": dict(zip(FEET, first_ticks[slot].tolist(), strict=True)),
                    "base_end_x_m": environment.state.base_pos[env_idx, 0].item(),
                }
            )
        first_ticks[ended] = 0
        seen[ended] = False
        ticks[ended] = 0
        original_reset(done)

    environment._reset = track_reset
    output.append((results, ticks, first_ticks))


def train_arm(config, checkpoint, output):
    contacts = []
    base_class = env.Go2VelocityTracking

    class ObservedEnvironment(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observe_platform(self, contacts)

    env.Go2VelocityTracking = ObservedEnvironment
    try:
        train.main(
            [
                "--device",
                "cpu",
                "--config",
                str(config),
                "--init-policy",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
    finally:
        env.Go2VelocityTracking = base_class
    if contacts:
        episodes, ticks, first_ticks = contacts[0]
        write_json(
            output / "platform-support.json",
            {
                "episodes": episodes,
                "open_episode_steps": ticks.tolist(),
                "open_first_support_steps": first_ticks.tolist(),
            },
        )


def replay(checkpoint, scene, start, output):
    policy, control = load_policy(checkpoint)
    sim = Go2MuJoCoSim(scene)
    controller = MuJoCoPolicy(sim, policy, control)
    controller.reset(start)
    geoms = {foot: sim.model.geom(foot).id for foot in FEET}
    radius = {foot: sim.model.geom_size[geom, 0] for foot, geom in geoms.items()}
    first_support = dict.fromkeys(FEET)
    rows = []
    for tick in range(step_count(13.0, controller.period_s)):
        command = np.array((0.0 if tick < step_count(0.6, controller.period_s) else 0.34, 0, 0))
        state = controller.step(command)
        torso = sim.base_has_external_contact()
        gravity = gravity_z(state)
        samples = _foot_samples(sim, geoms, state.sim_time_s)
        for foot in samples:
            if (
                first_support[foot.foot] is None
                and foot.contact
                and foot.center_x_m - radius[foot.foot] >= EDGE_X_M
                and foot.center_z_m - radius[foot.foot] <= 0.03
            ):
                first_support[foot.foot] = state.sim_time_s
        rows.append(
            {
                "time_s": state.sim_time_s,
                "base_m": state.base_pos_m.tolist(),
                "command": command.tolist(),
                "velocity": body_velocity(state).tolist(),
                "gravity_z": gravity,
                "torso_contact": torso,
                "finite": state.is_finite,
                "feet": [asdict(sample) for sample in samples],
            }
        )
        if not state.is_finite or torso or gravity > -0.5 or state.base_pos_m[0] >= FINISH_X_M:
            break
    final = rows[-1]
    write_json(output, rows)
    return {
        "first_lower_support_s": first_support,
        "peak_base_x_m": max(row["base_m"][0] for row in rows),
        "end_time_s": final["time_s"],
        "fell": final["torso_contact"] or final["gravity_z"] > -0.5,
        "finite": final["finite"],
        "crossed_finish": final["base_m"][0] >= FINISH_X_M,
    }


def main(checkpoint, config, output, scratch):
    torch.set_num_threads(4)
    output.mkdir()
    treatment = config.read_text()
    control = treatment.replace(
        "stair_platform_start_fraction = 0.25", "stair_platform_start_fraction = 0.0"
    )
    assert control != treatment
    for label, recipe in (("control", control), ("platform", treatment)):
        path = output / f"{label}.toml"
        path.write_text(recipe)
        print(f"GO2_PLATFORM_ARM {label} started", flush=True)
        train_arm(path, checkpoint, output / label)
        print(f"GO2_PLATFORM_ARM {label} training complete", flush=True)

    scene = generate_terrain(scratch / "stairs", "stairs")
    starts = {
        "ground": GO2_STANDING_BASE_POS_M,
        "platform": (EDGE_X_M - 0.75, 0.0, GO2_STANDING_BASE_POS_M[2] + HEIGHT_M),
    }
    checkpoints = {"source": checkpoint}
    checkpoints.update(
        {
            f"{arm}-{iteration:04d}": output / arm / f"policy-{iteration:04d}.pt"
            for arm in ("control", "platform")
            for iteration in (30, 60)
        }
    )
    replay_dir = output / "replay"
    replay_dir.mkdir()
    summary = {
        f"{name}-{spawn}": replay(policy, scene, start, replay_dir / f"{name}-{spawn}.json")
        for name, policy in checkpoints.items()
        for spawn, start in starts.items()
    }
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
