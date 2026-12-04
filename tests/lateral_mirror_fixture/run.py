"""Run the paired lateral mirror continuation and replay each checkpoint."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from go2_stride.mujoco.eval import evaluate_policy_in_mujoco
from go2_stride.rl.lateral_mirror import reflect_joints, reflect_observations
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import MOTIONS, STOP, score  # noqa: E402


def capture_lateral_observations(source):
    policy, control = load_policy(source)
    observations = {}
    for direction in ("left", "right"):
        frames = []

        def collect_frame(_module, args):
            frames.append(args[0].clone())

        with policy.actor.register_forward_pre_hook(collect_frame):
            summary, _ = evaluate_policy_in_mujoco(
                policy, control, schedule=(STOP, MOTIONS[direction], STOP)
            )
        assert summary.finite and not summary.fell
        batch = torch.stack(frames)
        lateral = batch[:, 1] != 0
        assert lateral.sum().item() == 300
        observations[direction] = batch[lateral]
    return observations


def evaluate(checkpoint, replay, observations):
    passed = score(checkpoint, replay, "four", video=False)
    policy, control = load_policy(checkpoint)
    with torch.inference_mode():
        errors = {
            direction: float(
                (policy(reflect_observations(batch)) - reflect_joints(policy(batch)))
                .square()
                .mean()
            )
            for direction, batch in observations.items()
        }
    if passed:
        for name, schedule in (
            ("change-direction", (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)),
            ("restart", (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)),
        ):
            evaluate_policy_in_mujoco(
                policy, control, schedule=schedule, video_out=replay / f"{name}.mp4"
            )
    return {"passes_four": passed, "action_mse_on_source_frames": errors}


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    source = fixture / "policy-0030.pt"
    recipe = (
        (fixture / "slip-05.toml")
        .read_text()
        .replace("checkpoint_every = 30", "checkpoint_every = 10")
    )
    evaluations = output / "replay"
    evaluations.mkdir()
    observations = capture_lateral_observations(source)
    results = {"source": evaluate(source, evaluations / "source", observations)}
    print(f"GO2_LATERAL_MIRROR source {json.dumps(results['source'])}", flush=True)
    for arm, coefficient in (("control", 0.0), ("mirror", 0.5)):
        path = output / f"{arm}.toml"
        path.write_text(recipe + f"\nlateral_mirror_coef = {coefficient}\n")
        run = output / arm
        print(f"GO2_LATERAL_MIRROR {arm} training started", flush=True)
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
                "30",
                "--config",
                str(path),
                "--init-policy",
                str(source),
                "--output",
                str(run),
            ],
            check=True,
        )
        for checkpoint in sorted(run.glob("policy-*.pt")):
            name = f"{arm}-{checkpoint.stem}"
            results[name] = evaluate(checkpoint, evaluations / name, observations)
            print(f"GO2_LATERAL_MIRROR {name} {json.dumps(results[name])}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
