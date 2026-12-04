"""Replay the six flat routes from a published checkpoint, one video per route.

This is the independent-review entry point for issue #156. It uses the same
schedules, evaluator and segment scorer as ``tools/run_scaled_flat_ppo.py`` so
the replay can be compared with a published ``summary.json``, but exports a
video for every route (the training launcher only exports ``restart``).

    uv run --locked python tools/review_flat_gait.py \
        --checkpoint /path/policy-0030.pt --output /tmp/go2-gait-review \
        --published-summary /path/scaled-flat-foot-slip/replay/slip-05-policy-0030/summary.json

``--published-summary`` is optional; when given, ``comparison.json`` records
per-route pass/fall/step agreement and the largest numeric deviation. Run from
the repository root so ``go2_stride`` is importable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402

from go2_stride.mujoco.eval import (  # noqa: E402
    FootSample,
    evaluate_policy_in_mujoco,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy  # noqa: E402

ROUTES = {
    **{name: (STOP, motion, STOP) for name, motion in list(MOTIONS.items())[:4]},
    "restart": (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP),
    "change-direction": (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP),
}

NUMERIC_ROLLOUT_FIELDS = (
    "completed_steps",
    "total_steps",
    "survival_time_s",
    "vx_rmse_m_s",
    "vy_rmse_m_s",
    "wz_rmse_rad_s",
    "distance_xy_m",
    "min_base_z_m",
)


def compare(published: dict, reproduced: dict) -> dict:
    """Compare route verdicts and the largest numeric deviations."""
    report = {}
    for name, expected in published.items():
        actual = reproduced.get(name)
        if actual is None:
            report[name] = {"status": "missing_in_replay"}
            continue
        rollout_deltas = {
            field: abs(expected["rollout"][field] - actual["rollout"][field])
            for field in NUMERIC_ROLLOUT_FIELDS
            if field in expected["rollout"] and field in actual["rollout"]
        }
        segment_deltas = [
            abs(a - b)
            for left, right in zip(expected["segments"], actual["segments"], strict=True)
            for a, b in zip(left.get("median", []), right.get("median", []), strict=True)
        ]
        report[name] = {
            "status": "match" if expected["pass"] == actual["pass"] else "verdict_mismatch",
            "published_pass": expected["pass"],
            "replayed_pass": actual["pass"],
            "fell_match": expected["rollout"]["fell"] == actual["rollout"]["fell"],
            "segment_pass_match": [s["pass"] for s in expected["segments"]]
            == [s["pass"] for s in actual["segments"]],
            "max_rollout_delta": max(rollout_deltas.values(), default=None),
            "max_segment_median_delta": max(segment_deltas, default=None),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--published-summary", type=Path)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=False)
    policy, control = load_policy(args.checkpoint)
    results = {}
    for name, schedule in ROUTES.items():
        feet: list[FootSample] = []
        video_path = args.output / f"{name}.mp4"
        summary, samples = evaluate_policy_in_mujoco(
            policy,
            control,
            schedule=schedule,
            foot_samples=feet,
            video_out=video_path,
        )
        save_trajectory_csv(args.output / f"{name}.csv", samples)
        with (args.output / f"{name}-feet.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, [field.name for field in fields(FootSample)])
            writer.writeheader()
            writer.writerows(asdict(foot) for foot in feet)
        complete = (
            summary.finite and not summary.fell and summary.completed_steps == summary.total_steps
        )
        segments = score_segments(samples, feet, schedule, control.period_s, complete)
        results[name] = {
            "rollout": asdict(summary),
            "segments": segments,
            "pass": all(segment["pass"] for segment in segments),
        }
        print(
            f"{name}: pass={results[name]['pass']} "
            f"steps={summary.completed_steps}/{summary.total_steps} fell={summary.fell} "
            f"video={video_path.name}",
            flush=True,
        )
    (args.output / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )
    if args.published_summary is not None:
        published = json.loads(args.published_summary.read_text(encoding="utf-8"))
        (args.output / "comparison.json").write_text(
            json.dumps(compare(published, results), indent=2, ensure_ascii=False) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
