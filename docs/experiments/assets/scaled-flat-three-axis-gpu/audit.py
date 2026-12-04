"""Independently recompute the Issue #182 replay verdicts from raw CSVs.

This deliberately does not import the scoring routine from
tools/run_scaled_flat_ppo.py. It re-derives segment boundaries from the command
columns of each velocity CSV, recomputes medians, absolute errors, planar speed
and complete foot swings from the paired ``*-feet.csv``, and compares every
field with the published ``summary.json``.

Usage::

  python docs/experiments/assets/scaled-flat-three-axis-gpu/audit.py \
      /path/to/three-axis-gpu-run

The output directory receives ``audit.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

FEET = ("FL", "FR", "RL", "RR")
COMMAND_KEYS = ("cmd_vx_m_s", "cmd_vy_m_s", "cmd_wz_rad_s")
MEASURED_KEYS = ("meas_vx_m_s", "meas_vy_m_s", "meas_wz_rad_s")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def command_segments(rows: list[dict[str, str]]) -> list[tuple[tuple[float, ...], int, int]]:
    segments: list[tuple[tuple[float, ...], int, int]] = []
    current: tuple[float, ...] | None = None
    start = 0
    for index, row in enumerate(rows):
        command = tuple(float(row[key]) for key in COMMAND_KEYS)
        if current is None:
            current, start = command, index
        elif command != current:
            segments.append((current, start, index))
            current, start = command, index
    if current is not None:
        segments.append((current, start, len(rows)))
    return segments


def complete_swings(feet_rows: list[dict[str, str]], start: int, end: int) -> dict[str, int]:
    by_foot: dict[str, list[bool]] = defaultdict(list)
    for row in feet_rows:
        by_foot[row["foot"]].append(row["contact"].strip().lower() == "true")
    counts = {}
    for foot in FEET:
        contacts = by_foot[foot][start:end]
        swings = 0
        last_contact = None
        for tick, contact in enumerate(contacts):
            if not contact:
                continue
            if last_contact is not None and tick - last_contact >= 3:
                swings += 1
            last_contact = tick
        counts[foot] = swings
    return counts


def recompute(
    rows: list[dict[str, str]],
    feet_rows: list[dict[str, str]],
    segments: list[tuple[tuple[float, ...], int, int]],
    complete: bool,
) -> list[dict]:
    results = []
    for command, start, end in segments:
        count = end - start
        window = rows[start + count // 2 : end]
        measured = [tuple(float(row[key]) for key in MEASURED_KEYS) for row in window]
        medians = [median([sample[axis] for sample in measured]) for axis in range(3)]
        errors = [
            median([abs(sample[axis] - command[axis]) for sample in measured])
            for axis in range(3)
        ]
        speed = median([math.hypot(sample[0], sample[1]) for sample in measured])
        swings = complete_swings(feet_rows, start, end)
        info = {
            "command": list(command),
            "samples": len(measured),
            "median": medians,
            "abs_error_median": errors,
            "speed_median_m_s": speed,
            "complete_swings": swings,
        }
        if any(command):
            tolerance = (0.15 if command[0] else 0.10, 0.10, 0.20)
            info["pass"] = bool(
                complete
                and all(errors[axis] <= tolerance[axis] for axis in range(3))
                and min(swings.values()) >= 2
            )
        else:
            info["pass"] = bool(complete and speed <= 0.08 and errors[2] <= 0.10)
        results.append(info)
    return results


def audit_summary(directory: Path) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    mismatches: list[str] = []
    max_deviation = 0.0
    moving_pass = stop_pass = moving_total = stop_total = 0
    for name, case in summary.items():
        rows = read_rows(directory / f"{name}.csv")
        feet_rows = read_rows(directory / f"{name}-feet.csv")
        rollout = case["rollout"]
        complete = bool(
            rollout["finite"]
            and not rollout["fell"]
            and rollout["completed_steps"] == rollout["total_steps"]
        )
        segments = command_segments(rows)
        if len(segments) != len(case["segments"]):
            mismatches.append(f"{name}: segment count {len(segments)} != {len(case['segments'])}")
            continue
        derived = recompute(rows, feet_rows, segments, complete)
        for index, (expected, actual) in enumerate(zip(case["segments"], derived)):
            for field in ("median", "abs_error_median"):
                deviation = max(
                    abs(a - b) for a, b in zip(expected[field], actual[field])
                )
                max_deviation = max(max_deviation, deviation)
            max_deviation = max(
                max_deviation, abs(expected["speed_median_m_s"] - actual["speed_median_m_s"])
            )
            if expected["pass"] != actual["pass"]:
                mismatches.append(f"{name} segment {index}: verdict differs")
            if any(expected["command"]):
                # The original scorer only records swing counts for moving segments.
                if expected.get("complete_swings") != actual["complete_swings"]:
                    mismatches.append(f"{name} segment {index}: swing counts differ")
                moving_total += 1
                moving_pass += int(actual["pass"])
            else:
                stop_total += 1
                stop_pass += int(actual["pass"])
    return {
        "routes": len(summary),
        "routes_pass": sum(case["pass"] for case in summary.values()),
        "moving_segments_pass": f"{moving_pass}/{moving_total}",
        "stop_segments_pass": f"{stop_pass}/{stop_total}",
        "falls": sum(case["rollout"]["fell"] for case in summary.values()),
        "max_numeric_deviation": max_deviation,
        "verdict_mismatches": mismatches,
    }


def audit_training(path: Path) -> dict:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    numeric = [
        value
        for row in lines
        for value in row.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return {
        "iterations": len(lines),
        "last_iteration": lines[-1]["iteration"],
        "final_transitions": lines[-1]["transitions"],
        "all_numeric_finite": all(math.isfinite(value) for value in numeric),
        "final_tracking_rmse": lines[-1]["tracking_rmse"],
        "final_command_step_counts": lines[-1]["command_step_counts"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    report = {
        "training_log": audit_training(root / "training/training.jsonl"),
        "four_reference": audit_summary(root / "four-reference"),
        "checkpoints": {},
    }
    for directory in sorted((root / "replay").iterdir()):
        if directory.is_dir():
            report["checkpoints"][directory.name] = audit_summary(directory)
    (root / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
