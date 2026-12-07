"""Replay a long stand and restart on the original and extended development ramps."""

import argparse
import csv
import json
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path

from eval_acceptance import STOP, cases, evaluate_case, load_mujoco_policy

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import CommandSegment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    policy, control = load_mujoco_policy(args.checkpoint)
    if not policy.config.forward_height_probes_m:
        parser.error("The ramp-edge comparison needs a forward-height checkpoint")
    args.output.mkdir()
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    report = {"split": "dev", "checkpoint_sha256": digest, "scenes": {}}
    for name in ("ramp", "ramp-platform"):
        case = cases("dev")[name]
        stand_start = sum(
            step_count(segment.duration_s, control.period_s) for _, segment in case.segments[:-1]
        )
        stop = replace(STOP, duration_s=6.0)
        segments = (
            *case.segments[:-1],
            ("stand", stop),
            ("restart", CommandSegment(3, 0.35, 0, 0)),
        )
        result = evaluate_case(
            replace(case, segments=segments),
            policy,
            control,
            args.output / name,
            "dev",
            video=not args.no_video,
            flat_forward_height=False,
        )
        last_stand = stand_start + step_count(stop.duration_s, control.period_s) - 1
        with (args.output / name / "velocity.csv").open(newline="") as stream:
            trajectory = list(csv.DictReader(stream))
        terrain = result["scenario"]["parameters"]
        edge_x = terrain["start_x_m"] + terrain["ramp_run_m"] + terrain["ramp_platform_m"]
        stop_x = float(trajectory[last_stand]["base_x_m"]) if len(trajectory) > last_stand else None
        end_x = float(trajectory[-1]["base_x_m"]) if trajectory else None
        report["scenes"][name] = result | {
            "platform_edge_x_m": edge_x,
            "base_x_at_end_of_stand_m": stop_x,
            "restart_forward_displacement_m": None if stop_x is None else end_x - stop_x,
        }
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'} {result['reasons']}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
