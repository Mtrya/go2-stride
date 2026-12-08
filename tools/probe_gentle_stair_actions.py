"""Measure same-state joint-target changes before the first stair contact."""

import argparse
import csv
import json
from pathlib import Path

import eval_perceptive_gentle_stage as replay
import torch

from go2_stride.interface import joint_targets_torch
from go2_stride.mujoco import control
from go2_stride.mujoco import eval as evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stair-rise-mm", choices=(12, 25), type=int, required=True)
    args = parser.parse_args()
    original_controller = evaluation.MuJoCoPolicy
    samples = []

    class PairedController(original_controller):
        def __init__(self, sim, *args, **kwargs):
            super().__init__(sim, *args, **kwargs)
            self.base_sensor = control.MuJoCoHeightSensor(sim, ((0.0, 0.0),))

        def step(self, *args, **kwargs):
            actor_step = self.policy.actor_step

            def compare_at_state(observation, state):
                mean, next_state = actor_step(observation, state)
                if self.sim.first_obstacle_contact is None:
                    flat = observation.clone()
                    start = self.policy.config.proprioceptive_size
                    flat[start:] = float(self.base_sensor.measure(self.telemetry)[0])
                    masked_mean, _ = actor_step(flat, state)
                    real = joint_targets_torch(mean.tanh(), self._control)
                    masked = joint_targets_torch(masked_mean.tanh(), self._control)
                    change = real - masked
                    samples.append(
                        {
                            "time_s": self.telemetry.sim_time_s,
                            "max_abs_scan_delta_m": float(
                                (observation[start:] - flat[start:]).abs().max()
                            ),
                            "joint_target_rms_rad": float(change.square().mean().sqrt()),
                            **dict(zip(self._control.joint_names, change.tolist(), strict=True)),
                        }
                    )
                return mean, next_state

            self.policy.actor_step = compare_at_state
            try:
                return super().step(*args, **kwargs)
            finally:
                self.policy.actor_step = actor_step

    evaluation.MuJoCoPolicy = PairedController
    try:
        with torch.inference_mode():
            status = replay.main(
                [str(args.checkpoint), str(args.output), "--stair-rise-mm", str(args.stair_rise_mm)]
            )
    finally:
        evaluation.MuJoCoPolicy = original_controller
    report = json.loads((args.output / "summary.json").read_text())
    contact = report["results"]["stairs"]["first_contact"]
    if contact is None or not samples:
        raise ValueError("The stair replay must reach a first obstacle contact")
    if any(row["time_s"] >= contact["sim_time_s"] for row in samples):
        raise ValueError("A sampled state followed the first obstacle contact")
    with (args.output / "same-state-actions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
