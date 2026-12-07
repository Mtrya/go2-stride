"""Diagnose horizontal tracking during the #372 running turn on flat ground."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path

import numpy as np
from eval_acceptance import cases, score_motion

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_motion_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.terrain import generate_terrain


def schedules():
    case = cases("dev")["speed-change"]
    phases, original = zip(*case.segments, strict=True)
    index = phases.index("turn-running")
    turn = original[index]
    variants = {"original": turn, "straight": replace(turn, vy_m_s=0.0, wz_rad_s=0.0)}
    for name, command in (
        ("original", turn),
        ("mirrored", replace(turn, vy_m_s=-turn.vy_m_s, wz_rad_s=-turn.wz_rad_s)),
    ):
        variants[name] = command
        variants[f"{name}-no-yaw"] = replace(command, wz_rad_s=0.0)
        variants[f"{name}-no-lateral"] = replace(command, vy_m_s=0.0)
    return index, {
        name: (*original[:index], command, *original[index + 1 :])
        for name, command in variants.items()
    }


def score_turn(rows, feet, motion, start, stop, period, target):
    if len(rows) < stop:
        return None
    window = rows[start:stop]
    score = score_motion(
        window, feet[start * 4 : stop * 4], motion[start:stop], period, target, "turn-running"
    )
    score["mean_body_velocity"] = np.mean(
        [(row.meas_vx_m_s, row.meas_vy_m_s, row.meas_wz_rad_s) for row in window], axis=0
    ).tolist()
    return score


def compare_lateral(results):
    def mean_lateral(name):
        score = results[name]["turn"]
        return None if score is None else score["mean_body_velocity"][1]

    comparisons = {}
    for name in ("original", "mirrored"):
        full = mean_lateral(name)
        no_yaw = mean_lateral(f"{name}-no-yaw")
        no_lateral = mean_lateral(f"{name}-no-lateral")
        straight = mean_lateral("straight")
        comparisons[name] = {
            "yaw_only_minus_straight_m_s": (
                None if no_lateral is None or straight is None else no_lateral - straight
            ),
            "combined_minus_yaw_only_m_s": (
                None if full is None or no_lateral is None else full - no_lateral
            ),
            "lateral_only_minus_straight_m_s": (
                None if no_yaw is None or straight is None else no_yaw - straight
            ),
        }
    return comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    policy, control = load_mujoco_policy(args.checkpoint)
    period = control.period_s
    index, plans = schedules()
    original = plans["original"]
    required_speed = max(segment.vx_m_s for segment in original)
    if required_speed > control.forward_speed_limit_m_s:
        parser.error(f"The checkpoint must support a forward command of {required_speed:g} m/s")
    prefix_steps = sum(step_count(segment.duration_s, period) for segment in original[:index])
    turn_steps = step_count(original[index].duration_s, period)
    stop = prefix_steps + turn_steps
    start = prefix_steps + turn_steps // 2
    args.output.mkdir(parents=True)
    scene = generate_terrain(args.output / "scene", "flat", "rough-development")
    results = {}
    expected_prefix = None
    for name, plan in plans.items():
        folder = args.output / name
        feet, motion = [], []
        result, trace = evaluate_policy_in_mujoco(
            policy,
            control,
            plan,
            scene,
            foot_samples=feet,
            motion_samples=motion,
            video_out=folder / "rollout.mp4" if args.video else None,
        )
        save_trajectory_csv(folder / "velocity.csv", trace)
        save_foot_trajectory_csv(folder / "feet.csv", feet)
        save_motion_trajectory_csv(folder / "body.csv", motion)
        prefix = (trace[:prefix_steps], feet[: 4 * prefix_steps], motion[:prefix_steps])
        if expected_prefix is None:
            expected_prefix = prefix
        elif prefix != expected_prefix:
            raise RuntimeError(f"{name}: shared straight-running prefix diverged")
        results[name] = {
            "schedule": [asdict(segment) for segment in plan],
            "finite": result.finite,
            "fell": result.fell,
            "completed_steps": result.completed_steps,
            "turn": score_turn(trace, feet, motion, start, stop, period, plan[index]),
        }
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    report = {
        "checkpoint_sha256": digest,
        "period_s": period,
        "scheduled_prefix_steps": prefix_steps,
        "identical_prefix_steps": len(expected_prefix[0]),
        "scored_turn_steps": [start, stop],
        "results": results,
        "paired_lateral_velocity": compare_lateral(results),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
