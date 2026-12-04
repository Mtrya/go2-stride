"""Reuse the fixed flat, terrain and extended-stop replays."""

import json
import sys
from pathlib import Path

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
