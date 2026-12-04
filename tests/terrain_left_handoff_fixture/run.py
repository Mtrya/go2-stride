"""Vary the time spent waiting before handing off to a left-step teacher."""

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


class Handoff(torch.nn.Module):
    def __init__(self, source, teacher, first_tick, last_tick):
        super().__init__()
        self.source = source
        self.teacher = teacher
        self.config = source.config
        self.first_tick = first_tick
        self.last_tick = last_tick
        self.tick = 0

    def initial_actor_state(self):
        return self.source.initial_actor_state()

    def actor_step(self, obs, state):
        teacher_active = self.first_tick <= self.tick < self.last_tick
        self.tick += 1
        policy = self.teacher if teacher_active else self.source
        return policy.actor_step(obs, state)


def cases():
    for name, prefix, waits in (
        ("standing", (), (0.8, 1.0, 1.2)),
        ("after-forward", (STOP, MOTIONS["forward"]), (0.6, 1.0, 1.4)),
    ):
        for wait in waits:
            before = (*prefix, CommandSegment(wait, 0, 0, 0))
            yield f"{name}-{round(wait * 1000):04d}ms", before, (*before, MOTIONS["left"], STOP)


def main(fixture, output):
    torch.set_num_threads(4)
    source, control = load_policy(fixture / "source.pt")
    teachers = {"source": source}
    for name in ("flat-four", "flat-three"):
        value, teacher_control = load_policy(fixture / f"{name}.pt")
        assert teacher_control == control
        assert value.config.actor_obs_size == source.config.actor_obs_size
        teachers[name] = value
    for value in teachers.values():
        assert value.config.actor_history == "none" and not value.config.forward_height_probes_m

    report = {}
    for name, teacher in teachers.items():
        folder = output / name
        folder.mkdir(parents=True)
        report[name] = {}
        for case, before, schedule in cases():
            first = sum(step_count(stage.duration_s, control.period_s) for stage in before)
            last = first + step_count(MOTIONS["left"].duration_s, control.period_s)
            wrapper = Handoff(source, teacher, first, last)
            feet = []
            rollout, samples = evaluate_policy_in_mujoco(
                wrapper, control, schedule, foot_samples=feet
            )
            complete = rollout.finite and not rollout.fell and len(samples) == rollout.total_steps
            assert len(feet) == 4 * len(samples)
            score = score_segments(samples, feet, schedule, control.period_s, complete)
            report[name][case] = {
                "prefix_steps": first,
                "rollout": asdict(rollout),
                "segments": score,
                "pass": all(stage["pass"] for stage in score),
            }
            save_trajectory_csv(folder / f"{case}.csv", samples)
            save_foot_trajectory_csv(folder / f"{case}-feet.csv", feet)
            print(f"GO2_TERRAIN_LEFT {name} {case} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
