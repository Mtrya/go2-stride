"""Measure whether anchoring motion actions preserves Go2 locomotion after stop training."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
from collection import (
    BATCH_SIZE,
    LEARNING_RATE,
    ROUNDS,
    SEED,
    STOP_QUOTA,
    UPDATES,
    collect_pool,
    command_groups,
    evaluate,
    load_actors,
    prioritize,
)
from stop_replay import LONG_STOP, STOP

from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.rl.policy import load_policy, save_policy

COEFFICIENTS = {"control": 0.0, "anchor-8": 8.0, "anchor-32": 32.0}


def additional_cases(smoke):
    cases = {}
    for sign, label in ((1, "positive"), (-1, "negative")):
        cases[f"gentle-yaw-{label}"] = (STOP, CommandSegment(6, 0, 0, sign * 0.10), LONG_STOP)
        if not smoke:
            cases[f"full-yaw-{label}"] = (
                STOP,
                CommandSegment(3, 0, 0, sign * COMMAND_LIMITS[2]),
                STOP,
            )
            cases[f"full-three-axis-{label}"] = (
                STOP,
                CommandSegment(1.2, sign * COMMAND_LIMITS[0], 0, 0),
                CommandSegment(3, *(sign * limit for limit in COMMAND_LIMITS)),
                STOP,
            )
    return cases


@torch.no_grad()
def fit_statistics(models, obs, target, reference, groups, scale):
    stats = {}
    for arm, model in models.items():
        prediction = model(obs)
        stats[arm] = {}
        for name, mask in groups.items():
            if not mask.any():
                stats[arm][name] = None
                continue
            output = prediction[mask]
            stats[arm][name] = {
                "target_rmse_rad": (output - target[mask]).square().mean().sqrt().item() * scale,
                "anchor_rmse_rad": (output - reference[mask]).square().mean().sqrt().item() * scale,
            }
    return stats


def train(start, control, output, batches, smoke):
    models = {arm: deepcopy(start).train() for arm in COEFFICIENTS}
    optimizers = {
        arm: torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
        for arm, model in models.items()
    }
    uniform, motion, stop = [torch.Generator().manual_seed(SEED + i) for i in range(3)]
    training = output / "training"
    training.mkdir()
    log = []
    for step in range(1, len(batches) + 1):
        pool = batches[:step]
        obs = torch.cat([batch[0] for batch in pool])
        target = torch.cat([batch[1]["nominal"] for batch in pool])
        ages = torch.cat([batch[2] for batch in pool])
        terrain = torch.cat([batch[4] for batch in pool])
        moving = obs[:, :3].ne(0).any(1)
        masks = command_groups(obs, ages > 0)
        groups = [mask.nonzero().flatten() for mask in masks]
        assert (ages[moving] == 0).all()
        stats_groups = {
            "moving": moving,
            "right": masks[1],
            "terrain_motion": moving & terrain,
            "first_second": (ages > 0) & (ages <= 50),
            "after_one_second": ages > 50,
        }
        with torch.no_grad():
            reference = start(obs)
        digest = sha256()
        sampled = torch.zeros(len(groups), dtype=torch.long)
        for _ in range(2 if smoke else UPDATES):
            indices = torch.randint(len(obs), (BATCH_SIZE,), generator=uniform)
            prioritize(indices, motion, groups)
            stop_group = groups[2]
            indices[64 : 64 + STOP_QUOTA] = stop_group[
                torch.randint(len(stop_group), (STOP_QUOTA,), generator=stop)
            ]
            digest.update(indices.numpy().tobytes())
            sampled += torch.stack([mask[indices].sum() for mask in masks])
            motion_indices = moving[indices]
            assert motion_indices.any() and (~motion_indices).any()
            for arm, model in models.items():
                prediction = model(obs[indices])
                target_loss = (prediction - target[indices]).square().mean()
                motion_delta = prediction[motion_indices] - reference[indices[motion_indices]]
                loss = target_loss + COEFFICIENTS[arm] * motion_delta.square().mean()
                assert torch.isfinite(loss)
                optimizers[arm].zero_grad(set_to_none=True)
                loss.backward()
                optimizers[arm].step()
        stats = fit_statistics(
            models, obs, target, reference, stats_groups, control.action_scale_rad
        )
        for arm, model in models.items():
            save_policy(training / f"{arm}-{step}.pt", model.eval(), control)
            model.train()
        log.append(
            {
                "round": step,
                "indices_sha256": digest.hexdigest(),
                "sampled": sampled.tolist(),
                "pool": [len(group) for group in groups],
                "fit": stats,
            }
        )
        print(f"GO2_STOP_ANCHOR round {step}: {sampled.tolist()}", flush=True)
    (training / "log.json").write_text(json.dumps(log, indent=2) + "\n")
    return {"start": start} | {arm: model.eval() for arm, model in models.items()}


def main(fixture, output, smoke):
    torch.set_num_threads(4)
    teacher, control = load_actors(fixture)
    start, start_control = load_policy(fixture / "stop-stratified-2.pt")
    assert start_control == control
    assert start.config.actor_history == "none" and not start.config.forward_height_probes_m
    output.mkdir()
    rounds = 2 if smoke else ROUNDS
    batches = collect_pool(teacher, control, output, rounds, smoke, include_terrain_mask=True)
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    config["anchor_coefficients"] = COEFFICIENTS
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    evaluate(
        train(start, control, output, batches, smoke),
        control,
        output,
        smoke,
        extra_flat=additional_cases(smoke),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
