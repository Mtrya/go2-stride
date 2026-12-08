"""Compare paired MuJoCo foot trajectories strictly before the first obstacle contact."""

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

FEET = ("FL", "FR", "RL", "RR")
COMMAND = ("cmd_vx_m_s", "cmd_vy_m_s", "cmd_wz_rad_s")
POSITION = ("center_x_m", "center_y_m", "center_z_m")
TIME_TOLERANCE_S = 1e-9


def _rows(path: Path, fields: tuple[str, ...]):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV columns {', '.join(sorted(missing))}")
        yield from reader


def _numbers(row: dict, fields: tuple[str, ...], path: Path) -> tuple[float, ...]:
    try:
        values = tuple(float(row[field]) for field in fields)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: expected numbers for {', '.join(fields)}") from error
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path}: expected finite numbers for {', '.join(fields)}")
    return values


def _same_time(first_s: float, second_s: float) -> bool:
    return math.isclose(first_s, second_s, rel_tol=0, abs_tol=TIME_TOLERANCE_S)


def _before(time_s: float, contact_s: float) -> bool:
    return time_s < contact_s and not _same_time(time_s, contact_s)


def _command_prefix(path: Path, contact_s: float) -> list[tuple]:
    fields = ("sim_time_s", *COMMAND)
    steps = []
    previous_s = -math.inf
    for row in _rows(path, fields):
        time_s, *command = _numbers(row, fields, path)
        if time_s < 0 or time_s <= previous_s:
            raise ValueError(f"{path}: velocity timestamps must increase")
        height = row.get("cmd_base_height_m")
        if height not in ("", None):
            (height,) = _numbers(row, ("cmd_base_height_m",), path)
        else:
            height = None
        steps.append((time_s, tuple(command), height))
        previous_s = time_s
        # This record holds the command applied during the interval containing contact.
        if not _before(time_s, contact_s):
            return steps
    raise ValueError(f"{path}: velocity trace ends before first contact at {contact_s:g} s")


def _foot_frames(path: Path, times_s: list[float], contact_s: float) -> list[dict]:
    rows = _rows(path, ("sim_time_s", "foot", *POSITION))
    groups = groupby(rows, key=lambda row: _numbers(row, ("sim_time_s",), path)[0])
    frames = []
    for expected_s in times_s:
        time_s, group = next(groups, (None, ()))
        if time_s is None or not _same_time(time_s, expected_s):
            raise ValueError(f"{path}: missing or misaligned foot frame at {expected_s:g} s")
        samples = list(group)
        feet = {row["foot"]: _numbers(row, POSITION, path) for row in samples}
        if len(samples) != len(FEET) or set(feet) != set(FEET):
            raise ValueError(f"{path}: expected one sample for each foot at {expected_s:g} s")
        frames.append(feet)
    remaining = next(groups, None)
    if remaining is not None and _before(remaining[0], contact_s):
        raise ValueError(f"{path}: unexpected pre-contact foot frame at {remaining[0]:g} s")
    return frames


def compare(
    obstacle_metrics: Path,
    obstacle_trajectory: Path,
    obstacle_feet: Path,
    control_trajectory: Path,
    control_feet: Path,
    output: Path,
    *,
    body_relative: bool = False,
) -> dict:
    """Write aligned foot coordinates and differences, optionally relative to the base."""
    metrics = json.loads(obstacle_metrics.read_text(encoding="utf-8-sig"))
    if not isinstance(metrics, dict):
        raise ValueError(f"{obstacle_metrics}: expected a JSON object")
    if "first_obstacle_contact" not in metrics:
        raise ValueError(f"{obstacle_metrics}: run the evaluator with --track-obstacle-contact")
    event = metrics["first_obstacle_contact"]
    if event is None:
        raise ValueError(f"{obstacle_metrics}: no obstacle contact was observed")
    if not isinstance(event, dict):
        raise ValueError(f"{obstacle_metrics}: first_obstacle_contact must be an object or null")
    (contact_s,) = _numbers(event, ("sim_time_s",), obstacle_metrics)
    if contact_s < 0:
        raise ValueError(f"{obstacle_metrics}: contact time must be nonnegative")

    obstacle_steps = _command_prefix(obstacle_trajectory, contact_s)
    control_steps = _command_prefix(control_trajectory, contact_s)
    if len(obstacle_steps) != len(control_steps):
        raise ValueError("velocity traces have different numbers of steps before contact")
    for (time_s, command, height), (control_s, control_command, control_height) in zip(
        obstacle_steps, control_steps, strict=True
    ):
        if not _same_time(time_s, control_s):
            raise ValueError(f"velocity timestamps differ at {time_s:g} and {control_s:g} s")
        if command != control_command:
            raise ValueError(f"velocity commands differ at {time_s:g} s")
        if height != control_height:
            raise ValueError(f"base height commands differ at {time_s:g} s")

    times_s = [time_s for time_s, _, _ in obstacle_steps[:-1]]
    obstacle_frames = _foot_frames(obstacle_feet, times_s, contact_s)
    control_frames = _foot_frames(control_feet, times_s, contact_s)
    if body_relative:
        for path, frames in (
            (obstacle_trajectory, obstacle_frames),
            (control_trajectory, control_frames),
        ):
            base_fields = ("base_x_m", "base_y_m", "base_z_m")
            for row, feet in zip(_rows(path, base_fields), frames):
                base = _numbers(row, base_fields, path)
                for foot, point in feet.items():
                    feet[foot] = tuple(p - b for p, b in zip(point, base, strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        columns = [
            f"{prefix}_{axis}_m" for prefix in ("obstacle", "control", "delta") for axis in "xyz"
        ]
        writer.writerow(("sim_time_s", "foot", *columns))
        for time_s, tested, control in zip(times_s, obstacle_frames, control_frames, strict=True):
            for foot in FEET:
                change = tuple(a - b for a, b in zip(tested[foot], control[foot], strict=True))
                writer.writerow((time_s, foot, *tested[foot], *control[foot], *change))
    return {
        "first_obstacle_contact": event,
        "pre_contact_control_steps": len(times_s),
        "paired_foot_samples": len(times_s) * len(FEET),
        "output": str(output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obstacle-metrics", type=Path, required=True)
    parser.add_argument("--obstacle-trajectory", type=Path, required=True)
    parser.add_argument("--obstacle-feet", type=Path, required=True)
    parser.add_argument("--control-trajectory", type=Path, required=True)
    parser.add_argument("--control-feet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--body-relative", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = compare(**vars(args))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
