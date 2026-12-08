"""Switch the actual/flat observation at the first control boundary after contact."""

import argparse
import json
import sys
from pathlib import Path

import eval_perceptive_gentle_stage as replay

from go2_stride.mujoco import control
from go2_stride.mujoco import eval as evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path, help="Summary of the uninterrupted starting mode")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    starts_flat = reference["flat_forward_height"]
    baseline = reference["results"]["stairs"]
    if baseline["scenario"]["parameters"]["stair_rise_m"] != 0.012:
        parser.error("Use an uninterrupted 12 mm stair summary")
    if baseline["first_contact"] is None:
        parser.error("The reference rollout must have an observed first contact")
    first_contact = baseline["first_contact"]["sim_time_s"]
    original_controller = evaluation.MuJoCoPolicy
    switched = {}

    class SwitchAtContact(original_controller):
        def step(self, *args, **kwargs):
            if not switched and self.telemetry.sim_time_s >= first_contact - 1e-9:
                self._flat_forward_height = not starts_flat
                probes = (
                    ((0.0, 0.0),)
                    if self._flat_forward_height
                    else (self.policy.config.forward_height_probes_m)
                )
                self._height_sensor = control.MuJoCoHeightSensor(self.sim, probes)
                switched.update(completed_ticks=self._ticks, switch_s=self.telemetry.sim_time_s)
            return super().step(*args, **kwargs)

    evaluation.MuJoCoPolicy = SwitchAtContact
    flags = ["--flat-forward-height"] if starts_flat else []
    try:
        status = replay.main(
            [str(args.checkpoint), str(args.output), "--stair-rise-mm", "12", *flags]
        )
    finally:
        evaluation.MuJoCoPolicy = original_controller
    path = args.output / "summary.json"
    report = json.loads(path.read_text())
    if not switched or report["checkpoint_sha256"] != reference["checkpoint_sha256"]:
        raise ValueError("The reference checkpoint must match and the switch must be reached")
    result = report["results"]["stairs"]
    if result["scenario"] != baseline["scenario"] or report["schedule"] != reference["schedule"]:
        raise ValueError("Reference and treatment use different scenes or commands")
    if result["first_contact"] != baseline["first_contact"]:
        raise ValueError("First contact does not match the uninterrupted reference")
    for name, per_tick in (("velocity.csv", 1), ("feet.csv", 4)):
        line_count = 1 + per_tick * switched["completed_ticks"]
        prior = (args.reference.parent / "stairs" / name).read_bytes().splitlines()
        current = (args.output / "stairs" / name).read_bytes().splitlines()
        if min(len(prior), len(current)) < line_count or prior[:line_count] != current[:line_count]:
            raise ValueError(f"{name}: trajectory differs before the intervention")
    report["scan_intervention"] = {
        "before_switch": "flat" if starts_flat else "actual",
        "after_switch": "actual" if starts_flat else "flat",
        "reference_contact_s": first_contact,
        **switched,
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
