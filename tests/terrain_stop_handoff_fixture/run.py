"""Test two stop teachers in the terrain policy's own MuJoCo states."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402


class StopHandoff(torch.nn.Module):
    def __init__(self, mover, stopper):
        super().__init__()
        self.mover = mover
        self.stopper = stopper
        self.config = mover.config
        self.has_moved = False
        self.teacher_ticks = 0

    def initial_actor_state(self):
        return self.mover.initial_actor_state()

    def actor_step(self, obs, state):
        stationary = not bool(obs[:3].any())
        self.has_moved |= not stationary
        use_teacher = self.has_moved and stationary
        self.teacher_ticks += use_teacher
        policy = self.stopper if use_teacher else self.mover
        return policy.actor_step(obs, state)


def main(fixture, output):
    torch.set_num_threads(4)
    mover, control = load_policy(fixture / "terrain-50.pt")
    assert control.period_s == 0.02
    assert mover.config.actor_history == "none" and not mover.config.forward_height_probes_m
    teachers = {"original": mover}
    for label in ("terrain-source", "flat-35"):
        policy, other_control = load_policy(fixture / f"{label}.pt")
        assert other_control == control
        assert policy.config.actor_obs_size == mover.config.actor_obs_size
        assert policy.config.actor_history == "none" and not policy.config.forward_height_probes_m
        teachers[label] = policy
    schedules = {
        name: (STOP, motion, CommandSegment(6.0, 0, 0, 0)) for name, motion in MOTIONS.items()
    }
    schedules["restart"] = (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)
    schedules["change-direction"] = (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)

    report = {}
    for label, teacher in teachers.items():
        folder = output / label
        folder.mkdir(parents=True)
        report[label] = {}
        for route, schedule in schedules.items():
            feet = []
            policy = StopHandoff(mover, teacher)
            rollout, samples = evaluate_policy_in_mujoco(
                policy, control, schedule, foot_samples=feet
            )
            assert rollout.finite and len(feet) == 4 * len(samples)
            original_schedule = (*schedule[:-1], STOP) if len(schedule) == 3 else schedule
            formal_steps = sum(
                step_count(segment.duration_s, control.period_s) for segment in original_schedule
            )
            complete = len(samples) >= formal_steps and (
                not rollout.fell or len(samples) > formal_steps
            )
            segments = score_segments(samples, feet, original_schedule, control.period_s, complete)
            save_trajectory_csv(folder / f"{route}.csv", samples)
            save_foot_trajectory_csv(folder / f"{route}-feet.csv", feet)
            report[label][route] = {
                "rollout": asdict(rollout),
                "teacher_ticks": policy.teacher_ticks,
                "segments": segments,
                "pass": all(segment["pass"] for segment in segments),
            }
            print(f"GO2_TERRAIN_STOP_HANDOFF {label} {route} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
