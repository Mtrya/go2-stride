"""Compare learned stopping with nominal joint targets after matched motion."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from functools import partial
from itertools import groupby
from math import hypot
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from yaw_replay import YawBlend, flat_cases, smoothstep

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE
from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import ReverseBlendPolicy
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.mujoco.video import FollowVideo
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from eval_terrain_candidate import SCENES, verdict  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, complete_swings, score_segments  # noqa: E402

VARIANTS = {"learned": 0.0, "nominal-024s": 0.24, "nominal-050s": 0.50}
LONG_STOP = replace(STOP, duration_s=6.0)
TRACE_COLUMNS = ("uses_nominal", "action_delta", *(f"action_{axis}" for axis in range(ACTION_SIZE)))


class StopTarget(torch.nn.Module):
    def __init__(self, mover, ramp_steps):
        super().__init__()
        self.mover = mover
        self.config = mover.config
        self.ramp_steps = ramp_steps
        self.moved = False
        self.stop_tick = 0
        self.start_action = None
        self.trace = []

    def initial_actor_state(self):
        return self.mover.initial_actor_state()

    def actor_step(self, obs, state):
        stationary = not bool(obs[:3].any())
        if not stationary:
            self.moved = True
            self.stop_tick = 0
        previous_action = obs[-ACTION_SIZE:]
        use_nominal = self.moved and stationary and self.ramp_steps > 0
        if use_nominal:
            if self.stop_tick == 0:
                self.start_action = previous_action.clone()
            weight = smoothstep(self.stop_tick / self.ramp_steps)
            target = self.start_action * (1.0 - weight)
            limit = 1.0 - torch.finfo(target.dtype).eps
            mean = target.clamp(-limit, limit).atanh()
            self.stop_tick += 1
        else:
            mean, state = self.mover.actor_step(obs, state)
        action = mean.tanh()
        delta = (action - previous_action).abs().max().item()
        self.trace.append((use_nominal, delta, *action.tolist()))
        return mean, state


class ReplayVideo(FollowVideo):
    """Record every fourth control step at the same playback speed."""

    def __init__(self, path, model, frame_period_s):
        super().__init__(path, model, frame_period_s * 4)
        self.width, self.height = 480, 270
        self.tick = 0

    def write(self, data, base_pos_m):
        if self.tick % 4 == 0:
            super().write(data, base_pos_m)
        self.tick += 1


def development_cases():
    cases = {
        name: (*schedule[:-1], LONG_STOP)
        for name, schedule in flat_cases().items()
        if not name.startswith("extreme-")
    }
    for name in ("forward", "left", "right"):
        cases[name] = (STOP, MOTIONS[name], LONG_STOP)
    cases["right-040-restart"] = (STOP, MOTIONS["turn-right"], LONG_STOP, MOTIONS["forward"], STOP)
    cases["backward-restart"] = (STOP, MOTIONS["backward"], LONG_STOP, MOTIONS["forward"], STOP)
    return cases


def stop_metrics(rows, feet, start, count, period, survived):
    segment = rows[start : start + count]
    if len(segment) != count:
        return {"fully_observed": False, "settled": False}
    speed = [hypot(row.meas_vx_m_s, row.meas_vy_m_s) for row in segment]
    yaw = [abs(row.meas_wz_rad_s) for row in segment]
    all_four = [
        all(foot.contact for foot in feet[tick * 4 : tick * 4 + 4])
        for tick in range(start, start + count)
    ]
    quiet = [
        support and v <= 0.02 and w <= 0.03
        for support, v, w in zip(all_four, speed, yaw, strict=True)
    ]
    streak = max((len(list(run)) for active, run in groupby(quiet) if active), default=0)
    end = start + count
    tail = min(count, step_count(2.0, period))
    tail_swings = complete_swings(feet, end - tail, end)
    tail_four = sum(all_four[-tail:]) / tail
    first, last = segment[-tail], segment[-1]
    tail_displacement = hypot(last.base_x_m - first.base_x_m, last.base_y_m - first.base_y_m)
    return {
        "fully_observed": True,
        "four_foot_quiet_streak_s": streak * period,
        "last_2s_four_foot_fraction": tail_four,
        "last_2s_complete_swings": tail_swings,
        "last_2s_speed_median_m_s": median(speed[-tail:]),
        "last_2s_abs_yaw_median_rad_s": median(yaw[-tail:]),
        "last_2s_net_translation_m": tail_displacement,
        "settled": (
            survived
            and count >= step_count(6.0, period)
            and streak >= step_count(0.50, period)
            and tail_four >= 0.95
            and not any(tail_swings.values())
            and median(speed[-tail:]) <= 0.02
            and median(yaw[-tail:]) <= 0.03
            and tail_displacement <= 0.02
        ),
    }


def replay(policy, control, schedule, path, *, scene=None, metadata=None, video_out=None):
    feet, clearance = [], []
    tracks_clearance = metadata is not None and metadata["terrain"] in {"stairs", "obstacles"}
    rollout, rows = evaluate_policy_in_mujoco(
        policy,
        control,
        schedule,
        scene_path=scene,
        foot_samples=feet,
        video_out=video_out,
        obstacle_clearance=clearance if tracks_clearance else None,
    )
    assert rollout.finite and len(rows) == rollout.completed_steps == len(policy.trace)
    assert len(feet) == 4 * len(rows)
    period = control.period_s
    complete = not rollout.fell and rollout.completed_steps == rollout.total_steps
    outcome = asdict(rollout)
    outcome["scene_path"] = Path(outcome["scene_path"]).name
    first_second = step_count(1.0, period)
    segments = score_segments(rows, feet, schedule, period, complete)
    report = {"rollout": outcome, "segments": segments}
    start = 0
    for info, segment in zip(segments, schedule, strict=True):
        count = step_count(segment.duration_s, period)
        if not any(info["command"]):
            survived = not rollout.fell or len(rows) > start + count
            info["stop_diagnostics"] = stop_metrics(rows, feet, start, count, period, survived)
            if count >= first_second:
                end = start + first_second
                passed_window = len(rows) >= end and (not rollout.fell or len(rows) > end)
                early = score_segments(
                    rows[start:end], feet[start * 4 : end * 4], (STOP,), period, passed_window
                )
                info["first_second"] = early[0]
        start += count
    if metadata is not None:
        outcome["route_completed"] = route_completed(
            rows,
            goal_x_m=metadata["route_goal_x_m"],
            half_width_m=metadata["route_half_width_m"],
        )
        if tracks_clearance:
            outcome["obstacle_clearance"] = asdict(clearance[0])
        report["terrain"] = verdict(outcome)
    save_trajectory_csv(path.with_suffix(".csv"), rows)
    save_foot_trajectory_csv(path.with_name(f"{path.name}-feet.csv"), feet)
    with path.with_name(f"{path.name}-actions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRACE_COLUMNS)
        writer.writerows(policy.trace)
    return report


def load_movers(fixture):
    terrain, control = load_policy(fixture / "terrain.pt")
    models = {}
    for name in ("terrain", "reverse", "turn-left", "turn-right", "stop-stratified-2"):
        model, model_control = (
            (terrain, control) if name == "terrain" else load_policy(fixture / f"{name}.pt")
        )
        assert model_control == control and model.config.actor_obs_size == OBSERVATION_SIZE
        assert model.config.actor_history == "none" and not model.config.forward_height_probes_m
        models[name] = model
    assert control.period_s == 0.02
    scales = control.observation_scales.command
    baseline = ReverseBlendPolicy(terrain, models["reverse"], scales[0]).eval()
    teacher = partial(YawBlend, baseline, models["turn-left"], models["turn-right"], scales, 0.20)
    return {"teacher": teacher, "student": lambda: models["stop-stratified-2"]}, control


def main(fixture, output, *, smoke=False, video=False):
    torch.set_num_threads(4)
    movers, control = load_movers(fixture)
    flat = development_cases()
    specs = SCENES
    if smoke:
        flat = {name: flat[name] for name in ("pure-standing-right-040", "right-040-restart")}
        specs = {"obstacles-55mm": SCENES["obstacles-55mm"]}
    schedules = {name: [asdict(segment) for segment in route] for name, route in flat.items()}
    metadata_by_route = {}
    report = {}
    output.mkdir()
    with TemporaryDirectory() as scratch, patch("go2_stride.mujoco.eval.FollowVideo", ReplayVideo):
        routes = {name: (None, None, schedule) for name, schedule in flat.items()}
        for name, (kind, parameters) in specs.items():
            folder = Path(scratch) / name
            scene = generate_terrain(folder, kind, "development", parameter_overrides=parameters)
            metadata = json.loads((folder / "terrain.json").read_text())
            standard = tuple(
                CommandSegment(**segment)
                for segment in json.loads((folder / "regular.json").read_text())
            )
            assert standard[-1] == STOP
            for suffix, schedule in (("", standard), ("-6s", (*standard[:-1], LONG_STOP))):
                key = f"terrain-{name}{suffix}"
                routes[key] = scene, metadata, schedule
                metadata_by_route[key] = metadata
                schedules[key] = [asdict(segment) for segment in schedule]
        for model_name, mover in movers.items():
            for variant, duration in VARIANTS.items():
                arm = f"{model_name}-{variant}"
                arm_report = report[arm] = {}
                for name, (scene, metadata, schedule) in routes.items():
                    ramp_steps = step_count(duration, control.period_s) if duration else 0
                    record = (
                        video
                        and name == "right-040-restart"
                        and variant in {"learned", "nominal-050s"}
                    )
                    arm_report[name] = replay(
                        StopTarget(mover(), ramp_steps),
                        control,
                        schedule,
                        output / arm / name,
                        scene=scene,
                        metadata=metadata,
                        video_out=output / arm / f"{name}.mp4" if record else None,
                    )
                print(f"GO2_STOP_TARGET {arm}: {len(arm_report)} replays", flush=True)
    manifest = {"period_s": control.period_s, "commands": schedules, "terrain": metadata_by_route}
    (output / "scenes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, smoke=args.smoke, video=args.video)
