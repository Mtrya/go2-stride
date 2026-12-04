"""Compare stop-specific tracking scales using matched Genesis continuations."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from go2_stride.mujoco.eval import evaluate_policy_in_mujoco
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import MOTIONS, STOP, score  # noqa: E402


def evaluate(checkpoint, replay):
    passed = score(checkpoint, replay, "four", video=False)
    if passed:
        policy, control = load_policy(checkpoint)
        for name, schedule in (
            ("change-direction", (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)),
            ("restart", (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)),
        ):
            evaluate_policy_in_mujoco(
                policy, control, schedule=schedule, video_out=replay / f"{name}.mp4"
            )
    return passed


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    source = fixture / "policy-0020.pt"
    recipe = (fixture / "slip-05.toml").read_text()
    recipe = recipe.replace("checkpoint_every = 30", "checkpoint_every = 10")
    evaluations = output / "replay"
    evaluations.mkdir()
    results = {"source": evaluate(source, evaluations / "source")}
    for arm in ("control", "stop-025"):
        path = output / f"{arm}.toml"
        arm_recipe = recipe
        if arm == "stop-025":
            arm_recipe = recipe.replace(
                "[environment]\n", "[environment]\nstop_linear_error_scale = 0.025\n"
            )
        path.write_text(arm_recipe)
        run = output / arm
        print(f"GO2_STOP_TRACKING {arm} training started", flush=True)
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
            results[name] = evaluate(checkpoint, evaluations / name)
            print(f"GO2_STOP_TRACKING {name} passes_four={results[name]}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
