"""Score lateral push response using matched MuJoCo evaluation runs."""

import argparse
import json
from math import isfinite
from pathlib import Path

from compare_pre_contact import COMMAND, _numbers, _rows, _same_time

FIELDS = ("sim_time_s", *COMMAND, "meas_vy_m_s", "base_y_m")


def _read_run(metrics_path: Path, trajectory_path: Path) -> tuple[dict, list[tuple[float, ...]]]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    rows = [_numbers(row, FIELDS, trajectory_path) for row in _rows(trajectory_path, FIELDS)]
    if len(rows) != metrics["completed_steps"]:
        raise ValueError(f"{trajectory_path}: sample count does not match evaluation metrics")
    return metrics, rows


def score(
    control: tuple[dict, list[tuple[float, ...]]],
    disturbed: tuple[dict, list[tuple[float, ...]]],
    speed_tolerance_m_s: float,
    hold_s: float,
) -> dict:
    """Measure excess lateral motion and time to sustained velocity recovery."""
    control_metrics, control_rows = control
    push_metrics, push_rows = disturbed
    if control_metrics.get("lateral_push") is not None:
        raise ValueError("The control run must have no push")
    push = push_metrics.get("lateral_push")
    if not push:
        raise ValueError("The disturbed metrics must include the applied lateral_push")
    if push.get("world_axis", "y") != "y":
        raise ValueError("Lateral push scoring requires a push along the world y axis")
    start_s, duration_s, force_n = (push[key] for key in ("start_s", "duration_s", "force_n"))
    if (
        not all(map(isfinite, (start_s, duration_s, force_n, speed_tolerance_m_s, hold_s)))
        or min(start_s, speed_tolerance_m_s) < 0
        or min(duration_s, hold_s) <= 0
    ):
        raise ValueError("Invalid push or recovery settings")
    if control_metrics["total_steps"] != push_metrics["total_steps"]:
        raise ValueError("Both runs must use the same full schedule")
    end_s = start_s + duration_s
    period_s = push_rows[0][0] if push_rows else 0.0
    if push_rows and period_s <= 0:
        raise ValueError("The first control sample must follow time zero")
    paired = []
    for reference, measured in zip(control_rows, push_rows):
        time_s = measured[0]
        if not _same_time(reference[0], time_s) or reference[1:4] != measured[1:4]:
            raise ValueError(f"The runs have different timestamps or commands at {time_s:g} s")
        if not _same_time(time_s, (len(paired) + 1) * period_s):
            raise ValueError("Expected uniform timestamps from the first control step")
        paired.append((time_s, reference[4], measured[4], measured[5] - reference[5]))

    pre_push = []
    during = []
    post_push = []
    if paired:
        # The sample at t contains the action and force used over (t - period, t].
        start_tick, end_tick = (round(t / period_s) for t in (start_s, end_s))
        if end_tick <= start_tick or not all(
            _same_time(tick * period_s, time_s)
            for tick, time_s in ((start_tick, start_s), (end_tick, end_s))
        ):
            raise ValueError("Push start and end must align with the control period")
        pre_push, during, post_push = (
            paired[:start_tick],
            paired[start_tick:end_tick],
            paired[end_tick:],
        )
    observed_end = bool(during and _same_time(during[-1][0], end_s))

    recovery_s = None
    in_band_since_s = None
    first_fall_s = min(
        (metric["survival_time_s"] for metric in (control_metrics, push_metrics) if metric["fell"]),
        default=None,
    )
    if observed_end:
        for time_s, baseline_vy, push_vy, _ in post_push:
            if first_fall_s is not None and (
                time_s > first_fall_s or _same_time(time_s, first_fall_s)
            ):
                break
            if abs(push_vy - baseline_vy) > speed_tolerance_m_s:
                in_band_since_s = None
                continue
            if in_band_since_s is None:
                in_band_since_s = time_s
            covered_s = time_s - in_band_since_s + period_s
            if covered_s > hold_s or _same_time(covered_s, hold_s):
                recovery_s = in_band_since_s - end_s
                break

    return {
        "push": push,
        "control_fell": control_metrics["fell"],
        "disturbed_fell": push_metrics["fell"],
        "control_finite": control_metrics["finite"],
        "disturbed_finite": push_metrics["finite"],
        "paired_samples": len(paired),
        "pre_push_samples": len(pre_push),
        "pre_push_peak_abs_delta_vy_m_s": max(
            (abs(row[2] - row[1]) for row in pre_push), default=None
        ),
        "pre_push_peak_abs_delta_world_y_m": max((abs(row[3]) for row in pre_push), default=None),
        "during_push_samples": len(during),
        "push_end_observed": observed_end,
        "control_push_window_peak_abs_vy_m_s": max((abs(row[1]) for row in during), default=None),
        "disturbed_push_window_peak_abs_vy_m_s": max((abs(row[2]) for row in during), default=None),
        "push_window_peak_abs_delta_vy_m_s": max(
            (abs(row[2] - row[1]) for row in during), default=None
        ),
        "post_push_samples": len(post_push),
        "post_push_peak_abs_delta_vy_m_s": max(
            (abs(row[2] - row[1]) for row in post_push), default=None
        ),
        "peak_abs_delta_world_y_m": max((abs(row[3]) for row in paired), default=None),
        "recovery_speed_tolerance_m_s": speed_tolerance_m_s,
        "recovery_hold_s": hold_s,
        "recovery_time_s": recovery_s,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for run in ("control", "disturbed"):
        parser.add_argument(f"--{run}-metrics", required=True, type=Path)
        parser.add_argument(f"--{run}-trajectory", required=True, type=Path)
    parser.add_argument("--speed-tolerance-m-s", type=float, default=0.10)
    parser.add_argument("--hold-s", type=float, default=0.50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = score(
            _read_run(args.control_metrics, args.control_trajectory),
            _read_run(args.disturbed_metrics, args.disturbed_trajectory),
            args.speed_tolerance_m_s,
            args.hold_s,
        )
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
