"""Replay six independent single-axis commands on the default MuJoCo flat scene."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.eval import (
    CommandSegment,
    TrajectorySample,
    evaluate_policy_in_mujoco,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy

AXES = ("vx_m_s", "vy_m_s", "wz_rad_s")
DIRECTIONS = (
    ("forward", "backward"),
    ("left", "right"),
    ("turn-left", "turn-right"),
)


def _measured_medians(samples: list[TrajectorySample]) -> dict[str, float] | None:
    if not samples:
        return None
    return {axis: median(getattr(sample, f"meas_{axis}") for sample in samples) for axis in AXES}


def probe(checkpoint: Path, output: Path) -> dict:
    """Save each trajectory and report the measured command and stop intervals."""
    policy, control = load_policy(checkpoint)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    settle_steps = max(1, round(1.0 / control.period_s))
    motion_steps = max(1, round(3.0 / control.period_s))
    stop = CommandSegment(settle_steps * control.period_s, 0.0, 0.0, 0.0)
    motion_start = settle_steps + motion_steps // 2
    motion_end = settle_steps + motion_steps
    stop_start = motion_end + settle_steps // 2

    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for axis, (names, limit) in enumerate(zip(DIRECTIONS, COMMAND_LIMITS, strict=True)):
        for name, sign in zip(names, (1, -1), strict=True):
            command = [0.0, 0.0, 0.0]
            command[axis] = sign * limit / 2
            motion = CommandSegment(motion_steps * control.period_s, *command)
            summary, samples = evaluate_policy_in_mujoco(
                policy, control, schedule=(stop, motion, stop)
            )
            trajectory = save_trajectory_csv(output / f"{name}.csv", samples)
            late_motion = samples[motion_start:motion_end]
            late_stop = samples[stop_start:]
            cases[name] = {
                "command": dict(zip(AXES, command, strict=True)),
                "metrics": asdict(summary),
                "late_motion_samples": len(late_motion),
                "late_motion_median": _measured_medians(late_motion),
                "late_stop_samples": len(late_stop),
                "late_stop_median": _measured_medians(late_stop),
                "trajectory": trajectory.name,
            }
    report = {
        "checkpoint_sha256": digest,
        "control_period_s": control.period_s,
        "settle_s": stop.duration_s,
        "motion_s": motion_steps * control.period_s,
        "stop_s": stop.duration_s,
        "expected_late_motion_samples": motion_end - motion_start,
        "expected_late_stop_samples": motion_end + settle_steps - stop_start,
        "cases": cases,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Go2 policy checkpoint")
    parser.add_argument("output", type=Path, help="New directory for the report and trajectories")
    args = parser.parse_args(argv)
    try:
        probe(args.checkpoint, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
