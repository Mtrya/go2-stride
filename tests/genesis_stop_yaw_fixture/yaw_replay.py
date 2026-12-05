"""Replay continuous yaw action blends on fixed development commands and scenes."""

import csv
import json
import sys
from dataclasses import asdict
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from go2_stride.interface import COMMAND_LIMITS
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
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from eval_terrain_candidate import SCENES, verdict  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402

TRANSLATION_LIMITS = {"base": None, "narrow": 0.20, "wide": 0.55}


def smoothstep(value):
    progress = min(1.0, max(0.0, value))
    return progress**2 * (3.0 - 2.0 * progress)


def yaw_weight(vx, vy, wz, translation_limit):
    if translation_limit is None:
        return 0.0
    rotation = smoothstep(abs(wz) / 0.40)
    translation = 1.0 - smoothstep(hypot(vx, vy) / translation_limit)
    return rotation * translation


class YawBlend(torch.nn.Module):
    def __init__(self, base, left, right, command_scales, translation_limit):
        super().__init__()
        self.base, self.left, self.right = base, left, right
        self.config = base.config
        self.command_scales = command_scales
        self.translation_limit = translation_limit
        self.trace = []
        self.previous_action = None

    def initial_actor_state(self):
        return None

    def actor_step(self, obs, state):
        vx, vy, wz = (value / scale for value, scale in zip(obs[:3].tolist(), self.command_scales))
        weight = yaw_weight(vx, vy, wz, self.translation_limit)
        if weight == 0.0:
            mean, _ = self.base.actor_step(obs, state)
        else:
            specialist = self.left if wz > 0.0 else self.right
            adjustment, _ = specialist.actor_step(obs, state)
            mean = adjustment
            if weight < 1.0:
                baseline, _ = self.base.actor_step(obs, state)
                bounded = baseline.tanh().lerp(adjustment.tanh(), weight)
                epsilon = torch.finfo(bounded.dtype).eps
                mean = bounded.clamp(-1.0 + epsilon, 1.0 - epsilon).atanh()
        action = mean.tanh()
        delta = (
            (action - self.previous_action).abs().max().item()
            if self.previous_action is not None
            else 0.0
        )
        self.previous_action = action
        self.trace.append((weight, delta))
        return mean, None


def flat_cases():
    forward, backward = MOTIONS["forward"], MOTIONS["backward"]
    cases = {}
    for start, prefix in (
        ("standing", (STOP,)),
        ("after-forward", (STOP, forward, STOP)),
        ("after-backward", (STOP, backward, STOP)),
    ):
        for direction, sign in (("right", -1), ("left", 1)):
            for magnitude, label in ((0.25, "025"), (0.40, "040")):
                name = f"pure-{start}-{direction}-{label}"
                cases[name] = (*prefix, CommandSegment(6, 0, 0, sign * magnitude), STOP)
    cases.update(
        {
            "backward": (STOP, backward, STOP),
            "backward-lower": (STOP, CommandSegment(6, -0.30, 0, 0), STOP),
            "backward-after-forward": (STOP, forward, STOP, backward, STOP),
        }
    )
    for name in ("combined-forward", "combined-backward"):
        cases[name] = (STOP, MOTIONS[name], STOP)
    for sign, name in ((1, "forward"), (-1, "backward")):
        cases[f"combined-low-{name}"] = (
            STOP,
            CommandSegment(6, sign * 0.20, -sign * 0.15, sign * 0.25),
            STOP,
        )
        cases[f"combined-slow-{name}"] = (
            STOP,
            CommandSegment(6, sign * 0.10, sign * 0.07, sign * 0.25),
            STOP,
        )
        cases[f"extreme-pure-{name}"] = (
            STOP,
            CommandSegment(3, 0, 0, sign * COMMAND_LIMITS[2]),
            STOP,
        )
        cases[f"extreme-combined-{name}"] = (
            STOP,
            CommandSegment(1.2, sign * COMMAND_LIMITS[0], 0, 0),
            CommandSegment(3, *(sign * limit for limit in COMMAND_LIMITS)),
            STOP,
        )
    cases["signed-yaw-steps"] = (
        STOP,
        *(CommandSegment(2, 0, 0, wz) for wz in (-0.25, -0.40, 0.25, 0.40)),
        STOP,
    )
    return cases


def replay(policy, control, schedule, output, *, scene=None, metadata=None):
    feet, clearance = [], []
    track_clearance = metadata is not None and metadata["terrain"] in {"stairs", "obstacles"}
    summary, rows = evaluate_policy_in_mujoco(
        policy,
        control,
        schedule,
        scene_path=scene,
        foot_samples=feet,
        obstacle_clearance=clearance if track_clearance else None,
    )
    assert summary.finite and len(policy.trace) == len(rows) == summary.completed_steps
    assert len(feet) == 4 * len(rows)
    complete = not summary.fell and summary.completed_steps == summary.total_steps
    stages = score_segments(rows, feet, schedule, control.period_s, complete)
    offset = 0
    for phase, segment in zip(stages, schedule):
        end = offset + step_count(segment.duration_s, control.period_s)
        samples = rows[offset:end]
        trace = policy.trace[offset:end]
        if samples:
            phase["world_delta_xy_m"] = [
                samples[-1].base_x_m - samples[0].base_x_m,
                samples[-1].base_y_m - samples[0].base_y_m,
            ]
            phase["max_yaw_weight"] = max(weight for weight, _ in trace)
            phase["command_boundary_max_action_delta"] = trace[0][1]
        offset = end
    outcome = asdict(summary)
    outcome["scene_path"] = Path(outcome["scene_path"]).name
    report = {"rollout": outcome, "segments": stages}
    if metadata is not None:
        outcome["route_completed"] = route_completed(
            rows,
            goal_x_m=metadata["route_goal_x_m"],
            half_width_m=metadata["route_half_width_m"],
        )
        if track_clearance:
            outcome["obstacle_clearance"] = asdict(clearance[0])
        report["terrain"] = verdict(outcome)
    save_trajectory_csv(output.with_suffix(".csv"), rows)
    save_foot_trajectory_csv(output.with_name(f"{output.name}-feet.csv"), feet)
    with output.with_name(f"{output.name}-actions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("yaw_weight", "max_action_delta"))
        writer.writerows(policy.trace)
    return report


def main(fixture, output, smoke=False):
    torch.set_num_threads(4)
    terrain, control = load_policy(fixture / "terrain.pt")
    actors = {}
    for label in ("reverse", "turn-left", "turn-right"):
        actor, actor_control = load_policy(fixture / f"{label}.pt")
        assert actor_control == control
        assert actor.config.actor_obs_size == terrain.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[label] = actor
    assert control.period_s == 0.02
    scales = control.observation_scales.command
    baseline = ReverseBlendPolicy(terrain, actors["reverse"], scales[0]).eval()

    cases = flat_cases()
    scene_specs = SCENES
    if smoke:
        cases = {key: cases[key] for key in ("pure-standing-right-040", "combined-slow-forward")}
        scene_specs = {"obstacles-55mm": SCENES["obstacles-55mm"]}
    report = {}
    output.mkdir()
    scene_info = output / "scene-definitions"
    scene_info.mkdir()
    with TemporaryDirectory() as scratch:
        scenes = {}
        for name, (kind, overrides) in scene_specs.items():
            folder = Path(scratch) / name
            scene = generate_terrain(folder, kind, "development", parameter_overrides=overrides)
            metadata = json.loads((folder / "terrain.json").read_text())
            schedule_json = json.loads((folder / "regular.json").read_text())
            (scene_info / f"{name}.json").write_text(
                json.dumps({"metadata": metadata, "schedule": schedule_json}, indent=2) + "\n"
            )
            scenes[name] = scene, metadata, tuple(CommandSegment(**item) for item in schedule_json)
        for variant, limit in TRANSLATION_LIMITS.items():
            folder = output / variant
            folder.mkdir()
            variant_report = {}
            for name, schedule in cases.items():
                policy = YawBlend(
                    baseline, actors["turn-left"], actors["turn-right"], scales, limit
                )
                variant_report[name] = replay(policy, control, schedule, folder / name)
            for name, (scene, metadata, schedule) in scenes.items():
                policy = YawBlend(
                    baseline, actors["turn-left"], actors["turn-right"], scales, limit
                )
                variant_report[f"terrain-{name}"] = replay(
                    policy,
                    control,
                    schedule,
                    folder / f"terrain-{name}",
                    scene=scene,
                    metadata=metadata,
                )
            report[variant] = variant_report
            print(
                f"GO2_TERRAIN_YAW_BLEND {variant}: {len(variant_report)} routes evaluated",
                flush=True,
            )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--smoke" in sys.argv[3:])
