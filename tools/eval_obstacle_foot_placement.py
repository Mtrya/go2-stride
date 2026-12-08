"""Replay an archived obstacle scene and measure foot placement on obstacle tops."""

import argparse
import csv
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
from go2_stride.mujoco.obstacle_contacts import TopContact, summarize_top_contacts
from go2_stride.mujoco.policy import load_mujoco_policy


def lateral_diagnostics(trace, terrain, clearance_s):
    goal_x_m = terrain["route_goal_x_m"]
    half_width_m = terrain["route_half_width_m"]
    exit_row = next((row for row in trace if abs(row.base_y_m) > half_width_m), None)
    goal_row = next((row for row in trace if row.base_x_m >= goal_x_m), None)
    stop_s = min(
        (row.sim_time_s for row in (exit_row, goal_row) if row is not None),
        default=float("inf"),
    )
    approach = [row for row in trace if row.cmd_vx_m_s > 0 and row.sim_time_s <= stop_s]
    return {
        "first_exit": asdict(exit_row) if exit_row is not None else None,
        "first_goal": asdict(goal_row) if goal_row is not None else None,
        "all_feet_clear_in_lane": clearance_s is not None
        and (exit_row is None or clearance_s < exit_row.sim_time_s),
        "max_abs_base_y_m": max((abs(row.base_y_m) for row in trace), default=None),
        "approach": {
            "steps": len(approach),
            "max_abs_base_y_m": max((abs(row.base_y_m) for row in approach), default=None),
            "body_lateral_velocity_rmse_m_s": (
                sqrt(sum((r.meas_vy_m_s - r.cmd_vy_m_s) ** 2 for r in approach) / len(approach))
                if approach
                else None
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("terrain_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speed", type=float, required=True, choices=(0.50, 0.75))
    parser.add_argument("--flat-forward-height", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--contact-point-velocity",
        action="store_true",
        help="Record instantaneous tangential foot speed at each top contact",
    )
    args = parser.parse_args(argv)
    terrain = json.loads((args.terrain_dir / "terrain.json").read_text())
    if terrain["terrain"] != "obstacles" or terrain["split"] != "rough-development":
        parser.error("Provide a rough-development obstacle scene")
    policy, control = load_mujoco_policy(args.checkpoint)
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    schedule = (CommandSegment(0.6, 0, 0, 0), CommandSegment(17.0, args.speed, 0, 0))
    feet, body, first_contact, clearance, tops = [], [], [], [], []
    evaluation, trace = evaluate_policy_in_mujoco(
        policy,
        control,
        schedule,
        args.terrain_dir / "scene.xml",
        foot_samples=feet,
        motion_samples=body,
        obstacle_contacts=first_contact,
        obstacle_clearance=clearance,
        top_contact_samples=tops,
        measure_top_contact_velocity=args.contact_point_velocity,
        flat_forward_height=args.flat_forward_height,
        video_out=args.output / "follow.mp4" if args.video else None,
    )
    save_trajectory_csv(args.output / "velocity.csv", trace)
    save_foot_trajectory_csv(args.output / "feet.csv", feet)
    save_motion_trajectory_csv(args.output / "body.csv", body)
    with (args.output / "top-contacts.csv").open("w", newline="") as stream:
        fields = list(TopContact.__dataclass_fields__)
        if not args.contact_point_velocity:
            fields.remove("contact_tangential_speed_m_s")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(asdict(sample) for sample in tops)
    report = {
        "checkpoint_sha256": digest,
        "terrain": terrain,
        "schedule": [asdict(segment) for segment in schedule],
        "flat_forward_height": args.flat_forward_height,
        "period_s": control.period_s,
        "evaluation": asdict(evaluation),
        "in_lane_finish": route_completed(
            trace, goal_x_m=terrain["route_goal_x_m"], half_width_m=terrain["route_half_width_m"]
        ),
        "first_contact": asdict(first_contact[0]) if first_contact else None,
        "clearance": asdict(clearance[0]) if clearance else None,
        "lateral": lateral_diagnostics(
            trace, terrain, clearance[0].first_all_feet_clear_s if clearance else None
        ),
        "foot_placement": summarize_top_contacts(
            tops, control.period_s, include_contact_velocity=args.contact_point_velocity
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if evaluation.finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
