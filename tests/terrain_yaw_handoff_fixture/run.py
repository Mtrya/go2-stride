"""Replay pure yaw with two actors from identical terrain-policy states."""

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
from blend_replay import Blend  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402


class YawHandoff(torch.nn.Module):
    def __init__(self, baseline, teacher, start, end):
        super().__init__()
        self.baseline = baseline
        self.teacher = teacher
        self.config = baseline.config
        self.start, self.end = start, end
        self.tick = 0

    def initial_actor_state(self):
        return None

    def actor_step(self, observation, state):
        actor = self.teacher if self.start <= self.tick < self.end else self.baseline
        self.tick += 1
        return actor.actor_step(observation, state)


def cases():
    prefixes = {
        "standing": (STOP,),
        "after-forward": (STOP, MOTIONS["forward"], STOP),
        "after-backward": (STOP, MOTIONS["backward"], STOP),
    }
    yaw = {"right-040": -0.4, "right-025": -0.25, "left-025": 0.25, "left-040": 0.4}
    for approach, prefix in prefixes.items():
        for label, wz in yaw.items():
            yield f"{approach}-{label}", prefix, CommandSegment(6.0, 0.0, 0.0, wz)


def main(fixture, output):
    torch.set_num_threads(4)
    base, control = load_policy(fixture / "terrain.pt")
    models = {}
    for label in ("reverse", "turn-right", "turn-left"):
        actor, actor_control = load_policy(fixture / f"{label}.pt")
        assert (
            actor_control == control and actor.config.actor_obs_size == base.config.actor_obs_size
        )
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        models[label] = actor
    assert control.period_s == 0.02
    report = {}
    for label in ("baseline", "turn-right", "turn-left"):
        folder = output / label
        report[label] = {}
        for case, prefix, yaw in cases():
            baseline = Blend(base, models["reverse"], control.observation_scales.command[0])
            teacher = models.get(label, baseline)
            start = sum(step_count(item.duration_s, control.period_s) for item in prefix)
            end = start + step_count(yaw.duration_s, control.period_s)
            policy = YawHandoff(baseline, teacher, start, end)
            schedule = (*prefix, yaw, STOP)
            feet = []
            outcome, rows = evaluate_policy_in_mujoco(policy, control, schedule, foot_samples=feet)
            assert (
                outcome.finite
                and len(rows) == outcome.completed_steps
                and len(feet) == 4 * len(rows)
            )
            complete = not outcome.fell and len(rows) == outcome.total_steps
            stages = score_segments(rows, feet, schedule, control.period_s, complete)
            report[label][case] = {
                "prefix_steps": start,
                "rollout": asdict(outcome),
                "segments": stages,
                "pass": all(stage["pass"] for stage in stages),
            }
            save_trajectory_csv(folder / f"{case}.csv", rows)
            save_foot_trajectory_csv(folder / f"{case}-feet.csv", feet)
        print(f"GO2_TERRAIN_YAW_HANDOFF {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
