"""Replay the #429 uniform-130 development scan with synchronized diagnostics."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest
from math import sqrt
from pathlib import Path

from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_motion_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.terrain import generate_terrain

SPEEDS = (0.50, 0.75)
WAITS_S = (0.0, 0.30, 0.60, 0.90)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true", help="Render all eight conditions")
    args = parser.parse_args(argv)
    policy, control = load_mujoco_policy(args.checkpoint)
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    scene = generate_terrain(
        args.output / "scene",
        "obstacles",
        "rough-development",
        seed=4919,
        parameter_overrides={"obstacle_height_m": 0.130, "obstacle_height_min_ratio": 1.0},
    )
    terrain = json.loads((scene.parent / "terrain.json").read_text())
    goal_x_m = terrain["route_goal_x_m"]
    half_width_m = terrain["route_half_width_m"]
    cases = {}
    for speed in SPEEDS:
        for wait in WAITS_S:
            label = f"uniform-130-{speed:.2f}-wait-{wait:.2f}"
            case_dir = args.output / label
            case_dir.mkdir()
            prelude = (CommandSegment(wait, 0, 0, 0),) if wait else ()
            schedule = (*prelude, CommandSegment(17.0, speed, 0, 0))
            feet, body, contacts, clearance = [], [], [], []
            summary, trace = evaluate_policy_in_mujoco(
                policy,
                control,
                schedule,
                scene,
                foot_samples=feet,
                motion_samples=body,
                obstacle_contacts=contacts,
                obstacle_clearance=clearance,
                video_out=case_dir / "follow.mp4" if args.video else None,
            )
            save_trajectory_csv(case_dir / "velocity.csv", trace)
            save_foot_trajectory_csv(case_dir / "feet.csv", feet)
            save_motion_trajectory_csv(case_dir / "body.csv", body)
            first_exit = next((row for row in trace if abs(row.base_y_m) > half_width_m), None)
            first_goal = next((row for row in trace if row.base_x_m >= goal_x_m), None)
            event_time = min(
                (row.sim_time_s for row in (first_exit, first_goal) if row is not None),
                default=float("inf"),
            )
            approach = [row for row in trace if row.cmd_vx_m_s > 0 and row.sim_time_s <= event_time]
            lateral_rmse = (
                sqrt(
                    sum((row.meas_vy_m_s - row.cmd_vy_m_s) ** 2 for row in approach) / len(approach)
                )
                if approach
                else None
            )
            in_lane_finish = route_completed(trace, goal_x_m=goal_x_m, half_width_m=half_width_m)
            cleared_s = clearance[0].first_all_feet_clear_s if clearance else None
            cleared_in_lane = cleared_s is not None and (
                first_exit is None or cleared_s < first_exit.sim_time_s
            )
            cases[label] = {
                "schedule": [asdict(segment) for segment in schedule],
                "finite": summary.finite,
                "completed_steps": summary.completed_steps,
                "fell": summary.fell,
                "in_lane_finish": in_lane_finish,
                "all_feet_clear_in_lane": cleared_in_lane,
                "passed": (
                    summary.finite and not summary.fell and in_lane_finish and cleared_in_lane
                ),
                "furthest_x_m": max((row.base_x_m for row in trace), default=None),
                "max_abs_base_y_m": max((abs(row.base_y_m) for row in trace), default=None),
                "approach": {
                    "steps": len(approach),
                    "max_abs_base_y_m": max((abs(row.base_y_m) for row in approach), default=None),
                    "body_lateral_velocity_rmse_m_s": lateral_rmse,
                },
                "first_goal": asdict(first_goal) if first_goal else None,
                "first_exit": asdict(first_exit) if first_exit else None,
                "first_contact": asdict(contacts[0]) if contacts else None,
                "clearance": asdict(clearance[0]) if clearance else None,
            }
    report = {"checkpoint_sha256": digest, "terrain": terrain, "cases": cases}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if all(case["finite"] for case in cases.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
