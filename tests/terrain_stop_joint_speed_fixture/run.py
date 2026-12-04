"""Paired terrain continuation with the same flat and rough-terrain replays."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from eval_terrain_candidate import main as evaluate_terrain  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, score  # noqa: E402


def settling_replays(checkpoint, output):
    policy, control = load_policy(checkpoint)
    assert control.period_s == 0.02
    output.mkdir(parents=True)
    summary = {}
    for name, motion in MOTIONS.items():
        feet = []
        rollout, samples = evaluate_policy_in_mujoco(
            policy,
            control,
            (STOP, motion, CommandSegment(6.0, 0, 0, 0)),
            foot_samples=feet,
        )
        assert rollout.finite and rollout.total_steps == 650
        assert len(samples) == rollout.completed_steps and len(feet) == 4 * len(samples)
        save_trajectory_csv(output / f"{name}.csv", samples)
        save_foot_trajectory_csv(output / f"{name}-feet.csv", feet)
        summary[name] = {"completed_steps": rollout.completed_steps, "fell": rollout.fell}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def evaluate(checkpoint, output, label):
    flat = output / "flat" / label
    score(checkpoint, flat, "all", video=False)
    flat_routes = json.loads((flat / "summary.json").read_text())
    terrain = output / "terrain" / label
    command = [str(checkpoint), str(terrain)]
    if label != "source":
        command += ["--scenes-dir", str(output / "terrain" / "source" / "scenes")]
    if evaluate_terrain(command):
        raise RuntimeError(f"Development terrain evaluation failed for {label}")
    terrain_report = json.loads((terrain / "summary.json").read_text())
    settling_replays(checkpoint, output / "settling" / label)
    return {
        "passed_flat_routes": [name for name, route in flat_routes.items() if route["pass"]],
        "passed_terrain_scenes": [
            name for name, scene in terrain_report["scenes"].items() if scene["pass"]
        ],
    }


def main(fixture, output):
    torch.set_num_threads(4)
    (output / "flat").mkdir(parents=True)
    (output / "terrain").mkdir()
    source = fixture / "terrain-50.pt"
    recipe = (fixture / "balanced.toml").read_text(encoding="utf-8")
    results = {"source": evaluate(source, output, "source")}
    for arm, cost in (("control", 0.0), ("stop-joint-speed", 0.03)):
        config = output / f"{arm}.toml"
        config.write_text(
            recipe.replace("[environment]\n", f"[environment]\nstop_joint_speed_cost = {cost}\n"),
            encoding="utf-8",
        )
        training = output / arm
        print(f"GO2_TERRAIN_STOP_JOINT_SPEED {arm} started", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "go2_stride.genesis.train",
                "--device",
                "cpu",
                "--num-envs",
                "48",
                "--rollout-steps",
                "24",
                "--iterations",
                "60",
                "--seed",
                "1",
                "--init-policy",
                str(source),
                "--config",
                str(config),
                "--output",
                str(training),
            ],
            check=True,
        )
        for checkpoint in sorted(training.glob("policy-*.pt")):
            label = f"{arm}-{checkpoint.stem}"
            results[label] = evaluate(checkpoint, output, label)
            print(f"GO2_TERRAIN_STOP_JOINT_SPEED {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
