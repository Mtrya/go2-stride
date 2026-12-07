"""Replay matched development conditions for the #408 perception-noise study."""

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
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.mujoco.video import FollowVideo

COURSES = (
    ("stairs", 0.34, {}),
    ("obstacles", 0.50, {"obstacle_height_m": 0.125}),
    ("rough", 0.50, {}),
    ("rubble", 0.50, {}),
)
WAITS_S = (0.0, 0.3, 0.6, 0.9)
MASK_DURATIONS_S = (0.0, 0.12, 0.30)


class ApproachMask:
    def __init__(self, sensor, probe_count: int, first_tick: int, ticks: int):
        self.sensor = sensor
        self.probe_count = probe_count
        self.window = range(first_tick, first_tick + ticks)
        self.tick = self.masked_frames = 0

    def measure(self, state):
        active = self.tick in self.window
        self.tick += 1
        if active:
            self.masked_frames += 1
            xy = np.asarray([state.base_pos_m[:2]])
            base_z = state.base_pos_m[2]
            height = base_z - self.sensor.surface_heights(xy, ray_z_m=base_z + 1.0)[0]
            return np.full(self.probe_count, height)
        return self.sensor.measure(state)


def replay(
    policy,
    control,
    scene: Path,
    kind: str,
    speed: float,
    wait_s: float,
    mask_s: float,
    output: Path,
    *,
    video: bool,
):
    output.mkdir(parents=True)
    sim = Go2MuJoCoSim(scene, track_obstacle_contact=True)
    driver = MuJoCoPolicy(sim, policy, control)
    period = control.period_s
    wait = step_count(wait_s, period) if wait_s else 0
    sensor = driver._height_sensor
    if sensor is None:
        raise ValueError("The #408 replay requires a policy with height probes")
    masked = None
    if mask_s:
        masked = ApproachMask(
            sensor,
            len(policy.config.forward_height_probes_m),
            wait + step_count(0.6, period),
            step_count(mask_s, period),
        )
        driver._height_sensor = masked
    commands = np.zeros((wait + step_count(16.0, period), 3))
    commands[wait:, 0] = speed
    feet = []
    clearance = [] if kind in ("stairs", "obstacles") else None
    clip = FollowVideo(output / "rollout.mp4", sim.model, period) if video else nullcontext()
    with clip as recording:
        summary, body = _rollout(
            driver,
            commands,
            [0.27] * len(commands),
            True,
            feet,
            recording,
            None,
            clearance,
            measure_height=True,
            motion_samples=None,
            push_axis="y",
        )
    geometry = json.loads(scene.with_name("terrain.json").read_text(encoding="utf-8"))
    reached = route_completed(
        body, goal_x_m=geometry["route_goal_x_m"], half_width_m=geometry["route_half_width_m"]
    )
    contact = sim.first_obstacle_contact
    cleared_at = clearance[0].first_all_feet_clear_s if clearance else None
    cleared = clearance is None or cleared_at is not None
    metrics = {
        **asdict(summary),
        "passed": reached and cleared and summary.finite and not summary.fell,
        "route_completed": reached,
        "first_all_feet_clear_s": cleared_at,
        "clearance_required": clearance is not None,
        "masked_frames": masked.masked_frames if masked else 0,
        "mask_delivered": masked is None or masked.masked_frames == len(masked.window),
        "first_contact_s": None if contact is None else contact.sim_time_s,
    }
    save_trajectory_csv(output / "body.csv", body)
    save_foot_trajectory_csv(output / "feet.csv", feet)
    return body, feet, metrics


def evaluate(checkpoint: Path, output: Path, scene_cache: Path) -> dict:
    torch.set_num_threads(1)
    policy, control = load_mujoco_policy(checkpoint)
    results = {}
    for kind, speed, changes in COURSES:
        directory = scene_cache / kind
        scene = directory / "scene.xml"
        if not scene.exists():
            scene = generate_terrain(
                directory, kind, "rough-development", parameter_overrides=changes
            )
        for wait_s in WAITS_S:
            full = None
            for mask_s in MASK_DURATIONS_S:
                label = f"{kind}-wait-{wait_s:g}-mask-{mask_s:g}"
                body, feet, metrics = replay(
                    policy,
                    control,
                    scene,
                    kind,
                    speed,
                    wait_s,
                    mask_s,
                    output / label,
                    video=kind == "obstacles" and wait_s == 0.6,
                )
                if not mask_s:
                    full = body, feet
                else:
                    start = step_count(wait_s + 0.6, control.period_s)
                    prefix = min(start, len(body), len(full[0]))
                    if (
                        body[:prefix] != full[0][:prefix]
                        or feet[: 4 * prefix] != full[1][: 4 * prefix]
                    ):
                        raise RuntimeError(f"Nonmatching pre-mask trajectory in {label}")
                    metrics["matched_prefix_frames"] = prefix
                results[label] = metrics
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
