"""Replay the historical 80 mm exploration routes before a joint continuation."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.terrain import generate_terrain

ROUTES = {"stairs": 8589934603, "obstacles": 8589934607}
SCHEDULE = (
    CommandSegment(0.6, 0.0, 0.0, 0.0),
    CommandSegment(6.4, 0.5, 0.0, 0.0),
    CommandSegment(1.0, 0.0, 0.0, 0.0),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--flat-forward-height", action="store_true")
    parser.add_argument(
        "--stair-rise-mm",
        type=int,
        choices=(12, 25, 45, 80),
        help="Replay only the stairs with this rise on the rough development geometry",
    )
    args = parser.parse_args(argv)
    policy, control = load_mujoco_policy(args.checkpoint)
    if args.flat_forward_height and not policy.config.forward_height_probes_m:
        parser.error("--flat-forward-height requires forward-height probes")
    with args.checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True)
    results = {}
    routes = ROUTES if args.stair_rise_mm is None else {"stairs": ROUTES["stairs"]}
    for kind, seed in routes.items():
        directory = args.output / kind
        split = "exploration"
        overrides = None
        if args.stair_rise_mm is not None:
            split = "rough-development"
            overrides = {"stair_rise_m": args.stair_rise_mm / 1000}
        scene = generate_terrain(
            directory / "scene", kind, split, seed=seed, parameter_overrides=overrides
        )
        scenario = json.loads(scene.with_name("terrain.json").read_text())
        feet, clearances, contacts = [], [], []
        rollout, trace = evaluate_policy_in_mujoco(
            policy,
            control,
            SCHEDULE,
            scene,
            foot_samples=feet,
            obstacle_clearance=clearances,
            obstacle_contacts=contacts,
            flat_forward_height=args.flat_forward_height,
        )
        save_trajectory_csv(directory / "velocity.csv", trace)
        save_foot_trajectory_csv(directory / "feet.csv", feet)
        width = scenario["route_half_width_m"]
        exit_s = next((row.sim_time_s for row in trace if abs(row.base_y_m) > width), None)
        goal = route_completed(trace, goal_x_m=scenario["route_goal_x_m"], half_width_m=width)
        clearance = clearances[0]
        clear_s = clearance.first_all_feet_clear_s
        clear_in_lane = clear_s is not None and (exit_s is None or clear_s < exit_s)
        results[kind] = {
            "scenario": scenario,
            "rollout": asdict(rollout),
            "first_contact": asdict(contacts[0]) if contacts else None,
            "first_exit_s": exit_s,
            "clearance": asdict(clearance),
            "clear_inside": clear_in_lane,
            "reached_goal": goal,
            "passed": (
                rollout.finite
                and not rollout.fell
                and rollout.completed_steps == rollout.total_steps
                and goal
                and clear_in_lane
            ),
        }
    report = {
        "checkpoint_sha256": digest,
        "flat_forward_height": args.flat_forward_height,
        "schedule": [asdict(segment) for segment in SCHEDULE],
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
