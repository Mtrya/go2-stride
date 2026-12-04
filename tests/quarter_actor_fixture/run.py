"""Measure the effect of the Actor step size on retained three-axis behavior."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from go2_stride.interface import joint_targets_torch
from go2_stride.mujoco.eval import evaluate_policy_in_mujoco
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import MOTIONS, STOP, score  # noqa: E402


def collect_source_states(source):
    policy, control = load_policy(source)
    assert policy.config.actor_history == "none" and not policy.config.normalize_observations
    states = {}

    def capture(_module, args):
        frames.append(args[0].clone())

    with policy.actor.register_forward_pre_hook(capture):
        for name, motion in MOTIONS.items():
            frames = []
            summary, _ = evaluate_policy_in_mujoco(policy, control, schedule=(STOP, motion, STOP))
            assert summary.completed_steps == summary.total_steps == 400
            states[name] = torch.stack(frames)
    return policy, control, states


def evaluate(checkpoint, output, source_targets, states):
    all_routes = score(checkpoint, output, "all", video=False)
    policy, control = load_policy(checkpoint)
    changes = {}
    with torch.inference_mode():
        for name, frames in states.items():
            targets = joint_targets_torch(policy(frames), control)
            delta = (targets - source_targets[name]).square().mean(dim=1).sqrt()
            changes[name] = {
                "motion": delta[50:350].median().item(),
                "stop": delta[350:].median().item(),
            }
    return {"all_routes": all_routes, "joint_target_drift_rad": changes}


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    source = fixture / "policy-0020.pt"
    initial_policy, control, states = collect_source_states(source)
    with torch.inference_mode():
        targets = {
            name: joint_targets_torch(initial_policy(x), control) for name, x in states.items()
        }
    torch.save({"observations": states, "joint_targets_rad": targets}, output / "source-probe.pt")
    recipe = (
        (fixture / "stance.toml")
        .read_text()
        .replace("[environment]\n", "[environment]\nstop_yaw_error_scale = 0.025\n")
    )
    replays = output / "replay"
    replays.mkdir()
    results = {"source": evaluate(source, replays / "source", targets, states)}
    for arm, multiplier in (("control", 1.0), ("quarter-actor", 0.25)):
        path = output / f"{arm}.toml"
        path.write_text(recipe + f"\nactor_learning_rate_multiplier = {multiplier}\n")
        training = output / arm
        print(f"GO2_QUARTER_ACTOR training {arm}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "go2_stride.genesis.train",
                "--device",
                "cpu",
                "--num-envs",
                "64",
                "--iterations",
                "60",
                "--init-policy",
                str(source),
                "--config",
                str(path),
                "--output",
                str(training),
            ],
            check=True,
        )
        for weight in sorted(training.glob("policy-*.pt")):
            label = f"{arm}-{weight.stem}"
            results[label] = evaluate(weight, replays / label, targets, states)
            print(
                f"GO2_QUARTER_ACTOR {label} all_routes={results[label]['all_routes']}", flush=True
            )
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
