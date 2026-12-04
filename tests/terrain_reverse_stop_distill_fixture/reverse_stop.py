"""Compare stop teachers from matched reverse-locomotion states."""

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


class Replay(torch.nn.Module):
    def __init__(self, mover, reverse, stopper, start, end):
        super().__init__()
        self.mover = mover
        self.reverse = reverse
        self.stopper = stopper
        self.config = mover.config
        self.start = start
        self.end = end
        self.tick = 0

    def initial_actor_state(self):
        return self.mover.initial_actor_state()

    def actor_step(self, obs, state):
        policy = self.mover
        if self.start <= self.tick < self.end:
            policy = self.reverse
        if self.tick >= self.end:
            policy = self.stopper
        self.tick += 1
        return policy.actor_step(obs, state)


def run_cases(policies, control, output):
    routes = {
        "backward": (STOP, MOTIONS["backward"]),
        "backward-lower": (STOP, CommandSegment(6, -0.30, 0, 0)),
        "backward-after-forward": (STOP, MOTIONS["forward"], STOP, MOTIONS["backward"]),
    }
    results = {}
    for label in ("demonstration", "full-0250", "full-0500"):
        mover = policies["source" if label == "demonstration" else label]
        reverse = policies["flat-three"] if label == "demonstration" else mover
        stops = {
            "control": mover,
            **{name: policies[name] for name in ("terrain", "flat-35")},
        }
        results[label] = {}
        for route, prefix in routes.items():
            end = sum(step_count(phase.duration_s, control.period_s) for phase in prefix)
            start = end - step_count(prefix[-1].duration_s, control.period_s)
            formal = (*prefix, STOP)
            full = (*prefix, CommandSegment(6, 0, 0, 0))
            results[label][route] = {}
            for stop_label, stopper in stops.items():
                path = output / label / route / stop_label
                path.mkdir(parents=True)
                feet = []
                replay = Replay(mover, reverse, stopper, start, end)
                rollout, samples = evaluate_policy_in_mujoco(
                    replay, control, full, foot_samples=feet
                )
                assert (
                    rollout.finite and len(feet) == 4 * len(samples) == 4 * rollout.completed_steps
                )
                formal_steps = end + step_count(STOP.duration_s, control.period_s)
                prefix_complete = len(samples) > end or (len(samples) == end and not rollout.fell)
                stop_complete = len(samples) > formal_steps or (
                    len(samples) == formal_steps and not rollout.fell
                )
                reverse_score = score_segments(
                    samples, feet, prefix, control.period_s, prefix_complete
                )[-1]
                stop_score = score_segments(samples, feet, formal, control.period_s, stop_complete)[
                    -1
                ]
                results[label][route][stop_label] = {
                    "rollout": asdict(rollout),
                    "stop_start_tick": end,
                    "reverse": reverse_score,
                    "first_second": stop_score,
                }
                save_trajectory_csv(path / "trajectory.csv", samples)
                save_foot_trajectory_csv(path / "feet.csv", feet)
                print(f"GO2_TERRAIN_REVERSE_STOP {label} {route} {stop_label}", flush=True)
    return results


def main(fixture, output):
    torch.set_num_threads(4)
    labels = ("source", "flat-three", "full-0250", "full-0500", "terrain", "flat-35")
    loaded = {name: load_policy(fixture / f"{name}.pt") for name in labels}
    source, control = loaded["source"]
    assert control.period_s == 0.02
    for actor, actual_control in loaded.values():
        assert actual_control == control
        assert actor.config.actor_obs_size == source.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
    report = run_cases({name: pair[0] for name, pair in loaded.items()}, control, output)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
