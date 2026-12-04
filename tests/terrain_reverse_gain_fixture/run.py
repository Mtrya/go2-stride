"""Compare three physical command thresholds with fixed source and reverse actors."""

import json
import sys
from dataclasses import asdict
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
from blend_replay import schedules  # noqa: E402
from run_scaled_flat_ppo import STOP, score_segments  # noqa: E402

THRESHOLDS = (0.30, 0.20, 0.15)


class Blend(torch.nn.Module):
    def __init__(self, source, reverse, control, threshold):
        super().__init__()
        self.source = source
        self.reverse = reverse
        self.config = source.config
        self.command_scale = control.observation_scales.command[0]
        self.threshold = threshold
        self.trace = []

    def initial_actor_state(self):
        return None

    def actor_step(self, observation, state):
        progress = (-observation[0] / self.command_scale / self.threshold).clamp(0.0, 1.0)
        weight = (progress.square() * (3.0 - 2.0 * progress)).item()
        if weight == 1.0:
            mean, _ = self.reverse.actor_step(observation, state)
        else:
            mean, _ = self.source.actor_step(observation, state)
            if weight > 0.0:
                correction, _ = self.reverse.actor_step(observation, state)
                bounded = mean.tanh().lerp(correction.tanh(), weight)
                epsilon = torch.finfo(bounded.dtype).eps
                mean = bounded.clamp(-1.0 + epsilon, 1.0 - epsilon).atanh()
        self.trace.append((weight, mean.tanh().tolist()))
        return mean, None


def replay(folder, name, schedule, source, reverse, control, threshold):
    policy = Blend(source, reverse, control, threshold)
    feet = []
    result, rows = evaluate_policy_in_mujoco(policy, control, schedule, foot_samples=feet)
    assert result.finite and len(rows) == len(policy.trace) and len(feet) == 4 * len(rows)
    complete = not result.fell and len(rows) == result.total_steps
    phases = score_segments(rows, feet, schedule, control.period_s, complete)
    save_trajectory_csv(folder / f"{name}.csv", rows)
    save_foot_trajectory_csv(folder / f"{name}-feet.csv", feet)
    if name in (
        "reverse-speed-change",
        "reverse-to-forward",
        "reverse-combined",
        "low-015",
        "low-020",
    ):
        (folder / f"{name}-actions.json").write_text(json.dumps(policy.trace) + "\n")
    return {
        "rollout": asdict(result),
        "segments": phases,
        "pass": all(phase["pass"] for phase in phases),
    }


def main(fixture, output):
    torch.set_num_threads(4)
    source, control = load_policy(fixture / "source.pt")
    reverse, other = load_policy(fixture / "student.pt")
    assert control == other and control.period_s == 0.02
    for actor in (source, reverse):
        assert actor.config.actor_obs_size == source.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
    flat, extra = schedules()
    extra.extend(
        (name, (STOP, CommandSegment(6.0, velocity, 0, 0), STOP))
        for name, velocity in (("low-015", -0.15), ("low-020", -0.20))
    )
    for threshold in THRESHOLDS:
        label = f"gain-{round(threshold * 100):03d}"
        for group, trials in (("flat", flat.items()), ("extra", extra)):
            folder = output / group / label
            report = {
                name: replay(folder, name, route, source, reverse, control, threshold)
                for name, route in trials
            }
            (folder / "summary.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        print(f"GO2_TERRAIN_REVERSE_GAIN {label} evaluated", flush=True)
    (output / "thresholds.json").write_text(json.dumps(THRESHOLDS) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
