"""Measure sustained speed, airborne fraction and diagonal support on flat ground."""

import argparse
import json
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path

import numpy as np

from go2_stride.mujoco.eval import (
    CommandSegment,
    FootSample,
    MotionSample,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_motion_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy


def _foot_metrics(feet: list[FootSample], start_s: float) -> dict:
    by_time: dict[float, dict[str, bool]] = {}
    for sample in feet:
        if sample.sim_time_s + 1e-9 >= start_s:
            by_time.setdefault(sample.sim_time_s, {})[sample.foot] = sample.contact
    contacts = list(by_time.values())
    if not contacts:
        return {
            "steps": 0,
            "airborne_fraction": None,
            "longest_airborne_run_s": None,
            "four_feet_contact_fraction": None,
            "diagonal_support_fraction": None,
        }
    airborne = [not any(step.values()) for step in contacts]
    four_feet = [len(step) == 4 and all(step.values()) for step in contacts]
    diagonal = [
        (step.get("FL", False) and step.get("RR", False))
        or (step.get("FR", False) and step.get("RL", False))
        for step in contacts
    ]
    times = sorted(by_time)
    period_s = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    longest_run = current = 0
    for flag in airborne:
        current = current + 1 if flag else 0
        longest_run = max(longest_run, current)
    return {
        "steps": len(contacts),
        "airborne_fraction": float(np.mean(airborne)),
        "longest_airborne_run_s": longest_run * period_s,
        "four_feet_contact_fraction": float(np.mean(four_feet)),
        "diagonal_support_fraction": float(np.mean(diagonal)),
    }


def probe(
    checkpoint: Path,
    output: Path,
    *,
    speeds: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 2.8),
    settle_s: float = 1.0,
    hold_s: float = 3.0,
    late_s: float = 1.5,
    allow_above_limit: bool = False,
) -> dict:
    policy, control = load_policy(checkpoint)
    if allow_above_limit:
        control = replace(
            control, forward_speed_limit_m_s=max(speeds, default=control.forward_speed_limit_m_s)
        )
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    cases = {}
    skipped = [
        speed for speed in speeds if speed > control.forward_speed_limit_m_s + 1e-9
    ]
    for speed in speeds:
        if speed in skipped:
            continue
        name = f"{speed:.1f}"
        feet: list[FootSample] = []
        motion: list[MotionSample] = []
        summary, trajectory = evaluate_policy_in_mujoco(
            policy,
            control,
            schedule=(
                CommandSegment(settle_s, 0.0, 0.0, 0.0),
                CommandSegment(hold_s, speed, 0.0, 0.0),
            ),
            foot_samples=feet,
            motion_samples=motion,
        )
        late_start = settle_s + hold_s - late_s
        late = [row for row in trajectory if row.sim_time_s + 1e-9 >= late_start]
        measured = np.array([row.meas_vx_m_s for row in late]) if late else np.array([])
        case = {
            "command_m_s": speed,
            "completed_steps": len(trajectory),
            "fell": summary.fell,
            "survival_time_s": summary.survival_time_s,
            "late_steps": len(late),
            "measured_vx_mean_m_s": float(measured.mean()) if measured.size else None,
            "measured_vx_rmse_m_s": (
                float(np.sqrt(np.mean(np.square(measured - speed)))) if measured.size else None
            ),
            **_foot_metrics(feet, late_start),
        }
        save_trajectory_csv(output / f"{name}-trajectory.csv", trajectory)
        save_foot_trajectory_csv(output / f"{name}-feet.csv", feet)
        save_motion_trajectory_csv(output / f"{name}-motion.csv", motion)
        cases[name] = case

    report = {
        "checkpoint_sha256": digest,
        "forward_speed_limit_m_s": control.forward_speed_limit_m_s,
        "settle_s": settle_s,
        "hold_s": hold_s,
        "late_s": late_s,
        "skipped_above_limit": skipped,
        "cases": cases,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speeds", type=float, nargs="+", default=(0.5, 1.0, 1.5, 2.0, 2.5, 2.8))
    parser.add_argument("--settle-s", type=float, default=1.0)
    parser.add_argument("--hold-s", type=float, default=3.0)
    parser.add_argument("--late-s", type=float, default=1.5)
    parser.add_argument(
        "--allow-above-limit",
        action="store_true",
        help="Raise the control forward limit to the largest requested speed (diagnostic only).",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = probe(
        args.checkpoint,
        args.output,
        speeds=tuple(args.speeds),
        settle_s=args.settle_s,
        hold_s=args.hold_s,
        late_s=args.late_s,
        allow_above_limit=args.allow_above_limit,
    )
    for name, case in report["cases"].items():
        print(
            f"{name} m/s: vx={case['measured_vx_mean_m_s']} "
            f"airborne={case['airborne_fraction']} "
            f"longest_air_s={case['longest_airborne_run_s']} fell={case['fell']}"
        )


if __name__ == "__main__":
    main()
