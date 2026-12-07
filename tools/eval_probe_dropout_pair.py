"""Evaluate matched full and temporarily obscured height scans for #368."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from go2_stride.mujoco.control import MuJoCoPolicy, step_count
from go2_stride.mujoco.eval import (
    _rollout,
    route_completed,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.mujoco.video import FollowVideo
from go2_stride.rl.policy import load_policy

COURSES = {
    "stairs-80mm": ("stairs", 8_589_934_603, {}),
    "obstacles-80mm": ("obstacles", 8_589_934_607, {}),
    "stairs-87mm": ("stairs", 368_101, {"stair_rise_m": 0.087, "stair_tread_m": 0.32}),
    "obstacles-87mm": (
        "obstacles",
        368_102,
        {"obstacle_height_m": 0.087, "obstacle_spacing_m": 0.52},
    ),
}
MASKS = {
    f"start-{start:.2f}-duration-{duration:.2f}": (start, duration)
    for start in (0.92, 1.58)
    for duration in (0.12, 0.30, 0.50)
}


class TimedScan:
    def __init__(self, sensor, start, duration, period):
        self.sensor = sensor
        first = step_count(start, period)
        self.window = range(first, first + step_count(duration, period))
        self.steps = self.masked_frames = 0

    def measure(self, telemetry):
        raw = self.sensor.measure(telemetry)
        masked = self.steps in self.window
        self.steps += 1
        self.masked_frames += masked
        return np.full_like(raw, telemetry.base_pos_m[2]) if masked else raw


def replay(policy, control, scene, output, mask=None, *, video=False):
    output.mkdir()
    sim = Go2MuJoCoSim(scene, track_obstacle_contact=True)
    driver = MuJoCoPolicy(sim, policy, control)
    sensor = driver._height_sensor
    if sensor is None:
        raise ValueError("The paired evaluation needs a forward-probe checkpoint")
    if mask is not None:
        driver._height_sensor = TimedScan(sensor, *mask, control.period_s)

    ticks = step_count(12.0, control.period_s)
    commands = np.zeros((ticks, 3))
    commands[step_count(0.6, control.period_s) : step_count(11.0, control.period_s), 0] = 0.5
    feet, clearance = [], []
    recording = (
        FollowVideo(output / "rollout.mp4", sim.model, control.period_s) if video else nullcontext()
    )
    with recording as clip:
        result, body = _rollout(
            driver,
            commands,
            [None] * ticks,
            True,
            feet,
            clip,
            None,
            clearance,
            measure_height=False,
            motion_samples=None,
            push_axis="y",
        )
    contact = sim.first_obstacle_contact
    geometry = json.loads(scene.with_name("terrain.json").read_text())
    save_trajectory_csv(output / "body.csv", body)
    save_foot_trajectory_csv(output / "feet.csv", feet)
    clear_time = clearance[0].first_all_feet_clear_s
    verdict = route_verdict(result, body, geometry, clear_time)
    return (
        body,
        feet,
        asdict(result)
        | {
            "first_contact_s": None if contact is None else contact.sim_time_s,
            "clearance_s": clear_time,
            "masked_frames": driver._height_sensor.masked_frames if mask is not None else 0,
        }
        | verdict,
    )


def route_verdict(result, body, geometry, clearance_s):
    half_width_m = geometry["route_half_width_m"]
    first_exit_s = next((row.sim_time_s for row in body if abs(row.base_y_m) > half_width_m), None)
    reached = route_completed(body, goal_x_m=geometry["route_goal_x_m"], half_width_m=half_width_m)
    cleared_in_lane = clearance_s is not None and (
        first_exit_s is None or clearance_s < first_exit_s
    )
    return {
        "first_lane_exit_s": first_exit_s,
        "reached_goal_in_lane": reached,
        "all_feet_clear_in_lane": cleared_in_lane,
        "pass": result.finite and not result.fell and reached and cleared_in_lane,
    }


def front_foot_peaks(feet, start_tick, frame_count):
    window = feet[4 * start_tick : 4 * (start_tick + frame_count)]
    return {
        name: max((sample.center_z_m for sample in window if sample.foot == name), default=None)
        for name in ("FL", "FR")
    }


def compare(baseline, masked, start, duration, period):
    body, feet, full_metrics = baseline
    changed, changed_feet, masked_metrics = masked
    start_tick = step_count(start, period)
    prefix = min(start_tick, len(body), len(changed))
    assert body[:prefix] == changed[:prefix]
    assert feet[: 4 * prefix] == changed_feet[: 4 * prefix]
    # Samples are recorded after each action, so the first masked result is at start_tick.
    mask_frames = min(
        step_count(duration, period),
        len(body) - prefix,
        len(changed) - prefix,
        masked_metrics["masked_frames"],
    )
    contacts = [
        record["first_contact_s"]
        for record in (full_metrics, masked_metrics)
        if record["first_contact_s"] is not None
    ]
    end = min(contacts) if contacts else float("inf")
    deltas = []
    for i, (a, b) in enumerate(zip(body, changed)):
        if i >= start_tick and a.sim_time_s < end:
            for fa, fb in zip(feet[4 * i : 4 * i + 4], changed_feet[4 * i : 4 * i + 4]):
                assert fa.foot == fb.foot and fa.sim_time_s == fb.sim_time_s == a.sim_time_s
                if fa.foot in {"FL", "FR"}:
                    deltas.append(
                        (
                            (fa.center_x_m - a.base_x_m) - (fb.center_x_m - b.base_x_m),
                            (fa.center_z_m - a.base_z_m) - (fb.center_z_m - b.base_z_m),
                        )
                    )
    return {
        "equal_prefix_frames": prefix,
        "pre_contact_foot_samples": len(deltas),
        "max_pre_contact_front_foot_xz_delta_m": (
            np.max(np.abs(deltas), axis=0).tolist() if deltas else None
        ),
        "paired_mask_window_frames": mask_frames,
        "mask_window_front_foot_peak_center_z_m": {
            "full": front_foot_peaks(feet, start_tick, mask_frames),
            "masked": front_foot_peaks(changed_feet, start_tick, mask_frames),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--course", choices=COURSES, help="Replay only this terrain course")
    parser.add_argument("--mask", choices=MASKS, help="Replay one mask and its unmasked control")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, control = load_policy(args.checkpoint)
    args.output.mkdir()
    reports = {}
    for name, (kind, seed, dimensions) in COURSES.items():
        if args.course is not None and name != args.course:
            continue
        folder = args.output / name
        folder.mkdir()
        scene = generate_terrain(
            folder / "scene", kind, "exploration", seed=seed, parameter_overrides=dimensions
        )
        full = replay(
            policy, control, scene, folder / "full", video=args.video and args.mask is None
        )
        cases = {"full": full[2]}
        for label, (start, duration) in MASKS.items():
            if args.mask is not None and label != args.mask:
                continue
            masked = replay(
                policy,
                control,
                scene,
                folder / label,
                (start, duration),
                video=args.video and (args.mask is not None or start == 0.92),
            )
            cases[label] = masked[2] | compare(full, masked, start, duration, control.period_s)
        reports[name] = cases
        print(f"GO2_GPU_EVAL {name}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
