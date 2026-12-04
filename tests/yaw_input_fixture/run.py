"""Compare yaw input scales from an equivalent physical input-output mapping."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from go2_stride.interface import joint_targets_torch, observation_torch
from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import score  # noqa: E402


def observations(control):
    rng = torch.Generator().manual_seed(1)
    count = 320
    command = torch.rand(count, 3, generator=rng) - 0.5
    command[:160, :2] = 0
    command[:, 2] *= 1.2
    quat = torch.zeros(count, 4)
    quat[:, 0] = 1
    gyro = torch.randn(count, 3, generator=rng) * 0.2
    nominal = torch.tensor(control.nominal_joint_pos_rad)
    pos = nominal + torch.randn(count, 12, generator=rng) * 0.2
    vel = torch.randn(count, 12, generator=rng) * 0.7
    action = torch.rand(count, 12, generator=rng) * 2 - 1
    return observation_torch(command, quat, gyro, pos, vel, action, control)


def yaw_probe(policy, control):
    inputs = observations(control)[:160]
    signed = [inputs.clone(), inputs.clone()]
    signed[0][:, 2] = 0.4 * control.observation_scales.command[2]
    signed[1][:, 2] = -0.4 * control.observation_scales.command[2]
    one, other = [joint_targets_torch(policy(x), control) for x in signed]
    return (one - other).square().mean(dim=1).sqrt().median().item()


@torch.no_grad()
def matched_initial_checkpoint(source, output):
    policy, control = load_policy(source)
    assert policy.config.actor_history == "none" and not policy.config.normalize_observations
    assert control.observation_scales.command == (2.0, 2.0, 0.25)
    scaled_control = replace(
        control, observation_scales=replace(control.observation_scales, command=(2.0, 2.0, 1.0))
    )
    scaled = deepcopy(policy)
    for network in (scaled.actor, scaled.critic):
        network[0].weight[:, 2].div_(4)
    save_policy(output, scaled, scaled_control)
    scaled, scaled_control = load_policy(output)
    old_obs, new_obs = [observations(cfg) for cfg in (control, scaled_control)]
    privilege = torch.zeros(old_obs.shape[0], 3)
    old_actions, new_actions = policy(old_obs), scaled(new_obs)
    old_values = policy.value(torch.cat((old_obs, privilege), dim=1))
    new_values = scaled.value(torch.cat((new_obs, privilege), dim=1))
    action_diff = (old_actions - new_actions).abs().amax().item()
    value_diff = (old_values - new_values).abs().amax().item()
    assert action_diff < 1e-6 and value_diff < 1e-6
    return {"max_action_difference": action_diff, "max_value_difference": value_diff}


def evaluate(checkpoint, output):
    passed = score(checkpoint, output, "all", video=False)
    policy, control = load_policy(checkpoint)
    with torch.inference_mode():
        probe = yaw_probe(policy, control)
    return {"all_routes": passed, "yaw_probe_median_rad": probe}


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    source = fixture / "policy-0030.pt"
    initial = output / "yaw-scale-1.0-initial.pt"
    agreement = matched_initial_checkpoint(source, initial)
    (output / "initial-equivalence.json").write_text(json.dumps(agreement, indent=2) + "\n")
    evaluations = output / "replay"
    evaluations.mkdir()
    results = {"source": evaluate(source, evaluations / "source")}
    recipe = (fixture / "three-axis.toml").read_text()
    for arm, checkpoint in (("control", source), ("yaw-scale-1.0", initial)):
        path = output / f"{arm}.toml"
        arm_recipe = (
            recipe
            if arm == "control"
            else recipe.replace("command = [2.0, 2.0, 0.25]", "command = [2.0, 2.0, 1.0]")
        )
        path.write_text(arm_recipe)
        print(f"GO2_YAW_INPUT {arm} training started", flush=True)
        training = output / arm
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
                str(checkpoint),
                "--config",
                str(path),
                "--output",
                str(training),
            ],
            check=True,
        )
        for weight in sorted(training.glob("policy-*.pt")):
            name = f"{arm}-{weight.stem}"
            results[name] = evaluate(weight, evaluations / name)
            print(f"GO2_YAW_INPUT {name} {json.dumps(results[name])}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
