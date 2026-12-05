"""Reserve post-motion stop samples while holding the right-turn and reverse quotas fixed."""

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import genesis as gs
import torch
from unified_replay import (
    BATCH_SIZE,
    ENVS,
    FLAT_COMMANDS,
    LEARNING_RATE,
    ROUNDS,
    SEED,
    UPDATES,
    collect,
    evaluate,
    load_actors,
)

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.terrain import TerrainCurriculumConfig
from go2_stride.rl.policy import save_policy

MOTIONS = ("backward", "right", "post_stop", "other")
STRATIFIED_FRACTION = 0.25
STOP_QUOTA = 32


def command_groups(observations, post_stop):
    vx, vy, wz = observations[:, :3].T
    backward = (vx < 0) & (vy == 0) & (wz == 0)
    right = (wz < 0) & (vx == 0) & (vy == 0)
    assert (observations[post_stop, :3] == 0).all()
    return backward, right, post_stop, ~(backward | right | post_stop)


def prioritize(indices, generator, groups):
    per_group = int(BATCH_SIZE * STRATIFIED_FRACTION / 2)
    for i, available in enumerate(groups[:2]):
        samples = torch.randint(len(available), (per_group,), generator=generator)
        indices[i * per_group : (i + 1) * per_group] = available[samples]


@torch.no_grad()
def motion_rmse(model, observations, targets, groups, scale):
    errors = (model(observations) - targets).square().mean(dim=-1)
    return {
        name: (errors[group].mean().sqrt().item() * scale if group.any() else None)
        for name, group in zip(MOTIONS, groups, strict=True)
    }


def train(teacher, control, output, smoke):
    environment = VelocityTrackingConfig(friction_ratio=(1.0, 1.0))
    terrain = TerrainCurriculumConfig()
    rounds, updates = (2, 2) if smoke else (ROUNDS, UPDATES)
    training = output / "training"
    training.mkdir()
    gs.init(backend=gs.cpu, seed=SEED, logging_level="error")
    try:
        env = Go2VelocityTracking(ENVS, control, environment, terrain, terrain_seed=SEED)
        config = {
            "rounds": rounds,
            "updates_per_round": updates,
            "seed": SEED,
            "num_envs": ENVS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "stratified_fraction": STRATIFIED_FRACTION,
            "post_stop_quota": STOP_QUOTA,
            "flat_commands": FLAT_COMMANDS,
            "genesis_version": version("genesis-world"),
            "torch_version": torch.__version__,
            "control": asdict(control),
            "terrain": asdict(terrain),
            "environment": asdict(environment),
            "physics": env.physics,
            "courses": env.terrain.courses,
        }
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        batches = [collect(env, teacher, teacher, i, smoke) for i in range(rounds)]
    finally:
        gs.destroy()

    paths = {}
    for arm in ("stratified", "stop-stratified"):
        model = deepcopy(teacher.base.base).train()
        optimizer = torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
        uniform_rng = torch.Generator().manual_seed(SEED)
        # Keep the common uniform portion identical in both arms.
        priority_rng = torch.Generator().manual_seed(SEED + 1)
        stop_rng = torch.Generator().manual_seed(SEED + 2)
        log = []
        for step in range(1, rounds + 1):
            observations = torch.cat([batch[0] for batch in batches[:step]])
            labels = torch.cat([batch[1] for batch in batches[:step]])
            post_stop = torch.cat([batch[5] for batch in batches[:step]])
            masks = command_groups(observations, post_stop)
            groups = [mask.nonzero().flatten() for mask in masks]
            sampled = torch.zeros(len(MOTIONS), dtype=torch.long)
            losses = []
            assert all(len(group) for group in groups)
            for _ in range(updates):
                indices = torch.randint(len(observations), (BATCH_SIZE,), generator=uniform_rng)
                prioritize(indices, priority_rng, groups)
                if arm == "stop-stratified":
                    first = int(BATCH_SIZE * STRATIFIED_FRACTION)
                    available = groups[2]
                    choice = torch.randint(len(available), (STOP_QUOTA,), generator=stop_rng)
                    indices[first : first + STOP_QUOTA] = available[choice]
                sampled += torch.stack([mask[indices].sum() for mask in masks])
                loss = (model(observations[indices]) - labels[indices]).square().mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            rmse = motion_rmse(model, observations, labels, masks, control.action_scale_rad)
            current = batches[step - 1]
            log.append(
                {
                    "round": step,
                    "pool_counts": dict(
                        zip(MOTIONS, (len(group) for group in groups), strict=True)
                    ),
                    "sample_counts": dict(zip(MOTIONS, sampled.tolist(), strict=True)),
                    "samples_by_terrain": torch.bincount(current[2], minlength=4).tolist(),
                    "first_loss": losses[0],
                    "last_loss": losses[-1],
                    "pool_target_rmse_rad": rmse,
                }
            )
            path = training / f"{arm}-{step}.pt"
            save_policy(path, model, control)
            paths[path.stem] = path
            print(f"GO2_GENESIS_STOP {arm} round {step}: {log[-1]['sample_counts']}", flush=True)
        (training / f"{arm}.json").write_text(json.dumps(log, indent=2) + "\n")
    return paths


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    teacher, control = load_actors(args.fixture)
    args.output.mkdir()
    paths = train(teacher, control, args.output, args.smoke)
    evaluate(teacher, control, paths, args.output, args.smoke)


if __name__ == "__main__":
    main(sys.argv[1:])
