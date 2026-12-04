"""Replay the original motion prefix and observe six seconds of zero command."""

import json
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
from run_scaled_flat_ppo import MOTIONS, STOP  # noqa: E402


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    summary = {}
    for label in ("terrain-50", "terrain-source"):
        policy, control = load_policy(fixture / f"{label}.pt")
        assert control.period_s == 0.02
        directory = output / label
        directory.mkdir()
        summary[label] = {}
        for name, motion in MOTIONS.items():
            feet = []
            rollout, velocity = evaluate_policy_in_mujoco(
                policy,
                control,
                (STOP, motion, CommandSegment(6.0, 0, 0, 0)),
                foot_samples=feet,
            )
            assert len(velocity) == rollout.completed_steps and len(feet) == 4 * len(velocity)
            assert rollout.total_steps == 650
            assert rollout.finite
            save_trajectory_csv(directory / f"{name}.csv", velocity)
            save_foot_trajectory_csv(directory / f"{name}-feet.csv", feet)
            summary[label][name] = {
                "completed_steps": rollout.completed_steps,
                "fell": rollout.fell,
            }
            print(f"GO2_TERRAIN_STOP_SETTLING {label} {name} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
