"""Score whether a policy keeps attempting the operator's commanded direction.

Reads the ``--metrics-out`` JSON and ``--trajectory-out`` CSV produced by
``go2-mujoco-eval --no-stop-on-fall``. It never reruns a simulation. The scorer
separates (a) normal tracking, (b) sustained extreme commands that are
physically infeasible, and (c) the pre-fall window in which the policy's intent
is still observable. See docs/experiments/operator-control-extreme-commands.md.

Usage:
  uv run --locked python tools/score_operator_control.py \
      --run 'flat-regular=metrics.json|trajectory.csv' \
      --run 'flat-extreme=metrics.json|trajectory.csv' \
      --output report.json

A ``|`` separates the two paths because Windows drive letters also contain
a colon.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

# A-priori thresholds. The stop thresholds reuse the repository's existing
# stopping criterion (0.08 m/s translation, 0.10 rad/s yaw). The first 0.2 s of
# each command segment is discarded as a transient.
TRANSIENT_S = 0.20
ALIGN_MIN = 0.70  # >=70% of pre-fall frames agree in sign => aligned
OPPOSE_MAX = 0.30  # <=30% agree, with non-trivial magnitude => opposed
OPPOSE_MIN_MAG_RATIO = 0.10
STALL_SPEED_M_S = 0.08  # measured planar speed below this => stalled
STOP_SPEED_M_S = 0.08
STOP_WZ_RAD_S = 0.10
MIN_FRAMES = 10  # fewer valid pre-fall frames => insufficient evidence

AXES = (
    ("vx", "m_s"),
    ("vy", "m_s"),
    ("wz", "rad_s"),
)


def _cmd(row: dict) -> tuple[float, float, float]:
    return tuple(float(row[f"cmd_{a}_{u}"]) for a, u in AXES)  # type: ignore[return-value]


def _meas(row: dict, axis: str, unit: str) -> float:
    return float(row[f"meas_{axis}_{unit}"])


@dataclass(frozen=True)
class AxisVerdict:
    axis: str
    command: float
    agree_fraction: float | None
    measured_median: float | None
    magnitude_ratio: float | None
    verdict: str  # aligned | opposed | mixed | not_commanded


@dataclass(frozen=True)
class SegmentVerdict:
    index: int
    command: tuple[float, float, float]
    start_s: float
    end_s: float
    frames_total: int
    frames_pre_fall: int
    frames_valid: int
    planar_speed_median_m_s: float | None
    axes: tuple[AxisVerdict, ...]
    verdict: str  # aligned | opposed | mixed | stalled | insufficient | released


@dataclass(frozen=True)
class RunVerdict:
    name: str
    scene: str | None
    protocol: str | None
    fell: bool
    survival_time_s: float
    total_steps: int
    completed_steps: int
    route_completed: bool | None
    finite: bool
    vx_rmse_m_s: float | None
    segments: tuple[SegmentVerdict, ...]
    release: dict | None
    max_command_pre_fall: dict | None


def _segments(rows: list[dict]) -> list[tuple[tuple[float, float, float], list[dict]]]:
    grouped: list[tuple[tuple[float, float, float], list[dict]]] = []
    for row in rows:
        cmd = _cmd(row)
        if not grouped or grouped[-1][0] != cmd:
            grouped.append((cmd, []))
        grouped[-1][1].append(row)
    return grouped


def _axis_verdict(axis: str, unit: str, command: float, values: list[float]) -> AxisVerdict:
    if command == 0:
        return AxisVerdict(axis, command, None, None, None, "not_commanded")
    agree = sum(1 for v in values if v * command > 0) / len(values)
    med = median(values)
    ratio = abs(med) / abs(command)
    if agree >= ALIGN_MIN:
        verdict = "aligned"
    elif agree <= OPPOSE_MAX and ratio >= OPPOSE_MIN_MAG_RATIO:
        verdict = "opposed"
    else:
        verdict = "mixed"
    return AxisVerdict(axis, command, round(agree, 4), round(med, 6), round(ratio, 4), verdict)


def score_run(name: str, metrics_path: Path, trajectory_path: Path) -> RunVerdict:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    with trajectory_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{trajectory_path}: empty trajectory")

    fell = bool(metrics["fell"])
    # With --no-stop-on-fall the CSV contains post-fall frames too. Only frames
    # up to the recorded first fall reflect the policy's commanded intent.
    fall_s = float(metrics["survival_time_s"]) if fell else math.inf

    grouped = _segments(rows)
    release_index = None
    for i in range(len(grouped) - 1, -1, -1):
        if grouped[i][0] == (0.0, 0.0, 0.0) and i != 0:
            release_index = i
            break

    segments: list[SegmentVerdict] = []
    release = None
    max_command_pre_fall = None
    for index, (cmd, group) in enumerate(grouped):
        start_s = float(group[0]["sim_time_s"])
        end_s = float(group[-1]["sim_time_s"])
        pre_fall = [r for r in group if float(r["sim_time_s"]) <= fall_s + 1e-9]
        valid = [r for r in pre_fall if float(r["sim_time_s"]) - start_s >= TRANSIENT_S]

        if index == release_index:
            speeds = [math.hypot(_meas(r, "vx", "m_s"), _meas(r, "vy", "m_s")) for r in valid]
            yaws = [abs(_meas(r, "wz", "rad_s")) for r in valid]
            speed_med = median(speeds) if speeds else None
            yaw_med = median(yaws) if yaws else None
            release = {
                "frames_valid": len(valid),
                "planar_speed_median_m_s": round(speed_med, 6) if speed_med is not None else None,
                "abs_wz_median_rad_s": round(yaw_med, 6) if yaw_med is not None else None,
                "stop_speed_threshold_m_s": STOP_SPEED_M_S,
                "stop_wz_threshold_rad_s": STOP_WZ_RAD_S,
                "settled": (
                    len(valid) >= MIN_FRAMES
                    and speed_med is not None
                    and yaw_med is not None
                    and speed_med <= STOP_SPEED_M_S
                    and yaw_med <= STOP_WZ_RAD_S
                ),
            }
            segments.append(
                SegmentVerdict(
                    index,
                    cmd,
                    round(start_s, 4),
                    round(end_s, 4),
                    len(group),
                    len(pre_fall),
                    len(valid),
                    round(speed_med, 6) if speed_med is not None else None,
                    (),
                    "released",
                )
            )
            continue

        if cmd == (0.0, 0.0, 0.0):
            segments.append(
                SegmentVerdict(
                    index,
                    cmd,
                    round(start_s, 4),
                    round(end_s, 4),
                    len(group),
                    len(pre_fall),
                    len(valid),
                    None,
                    (),
                    "released",
                )
            )
            continue

        if len(valid) < MIN_FRAMES:
            segments.append(
                SegmentVerdict(
                    index,
                    cmd,
                    round(start_s, 4),
                    round(end_s, 4),
                    len(group),
                    len(pre_fall),
                    len(valid),
                    None,
                    (),
                    "insufficient",
                )
            )
            continue

        speeds = [math.hypot(_meas(r, "vx", "m_s"), _meas(r, "vy", "m_s")) for r in valid]
        speed_med = median(speeds)
        axes = tuple(
            _axis_verdict(a, u, c, [_meas(r, a, u) for r in valid]) for (a, u), c in zip(AXES, cmd)
        )
        commanded = [v for v in axes if v.verdict != "not_commanded"]
        opposed = [v for v in commanded if v.verdict == "opposed"]
        if speed_med < STALL_SPEED_M_S:
            verdict = "stalled"
        elif opposed and all(v.verdict == "opposed" for v in commanded):
            verdict = "opposed"
        elif opposed:
            verdict = "mixed"
        elif all(v.verdict == "aligned" for v in commanded):
            verdict = "aligned"
        else:
            verdict = "mixed"
        segments.append(
            SegmentVerdict(
                index,
                cmd,
                round(start_s, 4),
                round(end_s, 4),
                len(group),
                len(pre_fall),
                len(valid),
                round(speed_med, 6),
                axes,
                verdict,
            )
        )
        # Track the largest sustained command. For the extreme protocol this is
        # the three-axis saturated segment; for regular it is the most demanding
        # segment, so the field is deliberately named "max_command".
        magnitude = math.sqrt(sum(c * c for c in cmd))
        if max_command_pre_fall is None or magnitude > max_command_pre_fall["_magnitude"]:
            x_start = float(valid[0]["base_x_m"])
            x_end = float(valid[-1]["base_x_m"])
            y_start = float(valid[0]["base_y_m"])
            y_end = float(valid[-1]["base_y_m"])
            max_command_pre_fall = {
                "_magnitude": magnitude,
                "segment_index": index,
                "verdict": verdict,
                "frames_valid": len(valid),
                "planar_speed_median_m_s": round(speed_med, 6),
                "base_x_start_m": round(x_start, 4),
                "base_x_end_m": round(x_end, 4),
                "base_x_travel_m": round(x_end - x_start, 4),
                "base_y_travel_m": round(y_end - y_start, 4),
                "axes": {v.axis: v.verdict for v in commanded},
            }

    if max_command_pre_fall is not None:
        max_command_pre_fall.pop("_magnitude")

    return RunVerdict(
        name=name,
        scene=(metrics.get("scenario") or {}).get("terrain"),
        protocol=(metrics.get("scenario") or {}).get("protocol"),
        fell=fell,
        survival_time_s=round(float(metrics["survival_time_s"]), 4),
        total_steps=int(metrics["total_steps"]),
        completed_steps=int(metrics["completed_steps"]),
        route_completed=metrics.get("route_completed"),
        finite=bool(metrics["finite"]),
        vx_rmse_m_s=metrics.get("vx_rmse_m_s"),
        segments=tuple(segments),
        release=release,
        max_command_pre_fall=max_command_pre_fall,
    )


def _parse_run(spec: str) -> tuple[str, Path, Path]:
    name, sep, rest = spec.partition("=")
    metrics, bar, trajectory = rest.partition("|")
    if not sep or not bar or not name:
        raise argparse.ArgumentTypeError(
            f"invalid --run {spec!r}; expected NAME=METRICS.json|TRAJECTORY.csv"
        )
    return name, Path(metrics), Path(trajectory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        type=_parse_run,
        required=True,
        metavar="NAME=METRICS.json|TRAJECTORY.csv",
        help="One evaluated rollout; repeat for each scene/protocol pair.",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    args = parser.parse_args(argv)

    runs = []
    for spec in args.run:
        name, metrics, trajectory = spec
        runs.append(score_run(name, metrics, trajectory))

    report = {
        "thresholds": {
            "transient_s": TRANSIENT_S,
            "align_min": ALIGN_MIN,
            "oppose_max": OPPOSE_MAX,
            "oppose_min_mag_ratio": OPPOSE_MIN_MAG_RATIO,
            "stall_speed_m_s": STALL_SPEED_M_S,
            "stop_speed_m_s": STOP_SPEED_M_S,
            "stop_wz_rad_s": STOP_WZ_RAD_S,
            "min_frames": MIN_FRAMES,
        },
        "interpretation_limits": [
            "Only frames up to the recorded first fall are treated as policy intent; "
            "post-fall motion is passive and is reported but never scored.",
            "A short pre-fall window (see frames_valid) cannot separate a commanded "
            "turn from tumbling; segregate 'mixed'/'opposed' yaw with video.",
            "'stalled' on stairs/obstacles can be physical obstruction rather than a "
            "policy refusing the command; compare with the flat-ground run and the "
            "base_x/base_y travel before drawing a control-authority conclusion.",
            "regular and extreme must be reported separately; an extreme fall is an "
            "expected consequence of a physically infeasible command, not a normal "
            "tracking failure.",
        ],
        "runs": {run.name: asdict(run) for run in runs},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.output.write_text(payload, encoding="utf-8")

    for run in runs:
        ep = run.max_command_pre_fall
        rel = run.release or {}
        print(
            f"{run.name}: scene={run.scene} protocol={run.protocol} "
            f"fell={run.fell} survival={run.survival_time_s:.2f}s "
            f"route={run.route_completed} "
            f"max_cmd_verdict={ep['verdict'] if ep else 'n/a'} "
            f"travel_m={ep['base_x_travel_m'] if ep else 'n/a'} "
            f"release_settled={rel.get('settled')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
