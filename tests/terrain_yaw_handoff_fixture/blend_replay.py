"""Compare two reverse specialists with a frozen base and a continuous command blend."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from backward_fit import cases as reverse_cases  # noqa: E402
from eval_terrain_candidate import SCENES, verdict  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402


def reverse_weight(command_m_s):
    progress = (-command_m_s / 0.30).clamp(0.0, 1.0)
    return progress.square() * (3.0 - 2.0 * progress)


class Blend(torch.nn.Module):
    def __init__(self, source, specialist, command_scale):
        super().__init__()
        self.source = source
        self.specialist = specialist
        self.config = source.config
        self.command_scale = command_scale
        self.trace = []

    def initial_actor_state(self):
        return self.source.initial_actor_state()

    def actor_step(self, obs, state):
        base_mean, _ = self.source.actor_step(obs, state)
        weight = reverse_weight(obs[0] / self.command_scale).item()
        if self.specialist is None or weight == 0.0:
            mean = base_mean
            weight = 0.0
        else:
            new_mean, _ = self.specialist.actor_step(obs, state)
            # Blend directly in bounded action space, keeping exact endpoints.
            if weight == 1.0:
                mean = new_mean
            else:
                action = base_mean.tanh().lerp(new_mean.tanh(), weight)
                eps = torch.finfo(action.dtype).eps
                mean = action.clamp(-1.0 + eps, 1.0 - eps).atanh()
        action = mean.tanh().tolist()
        self.trace.append((weight, action))
        return mean, None


def schedules():
    flat = {name: (STOP, motion, STOP) for name, motion in MOTIONS.items()}
    flat["restart"] = (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)
    flat["change-direction"] = (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)
    extra = [(name, schedule) for name, schedule, _ in reverse_cases()]
    extra.extend(
        (
            (
                "reverse-speed-change",
                (STOP, *(CommandSegment(2, x, 0, 0) for x in (-0.15, -0.30, -0.50, -0.15)), STOP),
            ),
            ("reverse-to-forward", (STOP, MOTIONS["backward"], MOTIONS["forward"], STOP)),
            ("reverse-combined", (STOP, CommandSegment(6, -0.20, 0.15, -0.25), STOP)),
        )
    )
    return flat, extra


def replay(source, specialist, control, schedule, folder, name, *, scene=None, capture=None):
    policy = Blend(source, specialist, control.observation_scales.command[0])
    feet = []
    kwargs = {"foot_samples": feet}
    if scene is not None:
        kwargs["scene_path"] = scene
    if capture is not None:
        kwargs["obstacle_clearance"] = capture
    contacts = [] if scene is not None else None
    if contacts is not None:
        kwargs["obstacle_contacts"] = contacts
    result, rows = evaluate_policy_in_mujoco(policy, control, schedule, **kwargs)
    assert result.finite and len(feet) == 4 * len(rows) == 4 * len(policy.trace)
    save_trajectory_csv(folder / f"{name}.csv", rows)
    save_foot_trajectory_csv(folder / f"{name}-feet.csv", feet)
    if name in {"reverse-speed-change", "reverse-to-forward", "reverse-combined"}:
        (folder / f"{name}-actions.json").write_text(json.dumps(policy.trace) + "\n")
    return result, rows, feet


def score_routes(source, specialist, control, definitions, folder):
    report = {}
    for name, schedule in definitions:
        rollout, rows, feet = replay(source, specialist, control, schedule, folder, name)
        complete = not rollout.fell and len(rows) == rollout.total_steps
        phases = score_segments(rows, feet, schedule, control.period_s, complete)
        report[name] = {
            "rollout": asdict(rollout),
            "segments": phases,
            "pass": all(stage["pass"] for stage in phases),
        }
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def score_terrain(source, specialist, control, scenes, folder):
    report = {}
    for name, (kind, _) in SCENES.items():
        path = scenes / name
        metadata = json.loads((path / "terrain.json").read_text())
        schedule = tuple(
            CommandSegment(**item) for item in json.loads((path / "regular.json").read_text())
        )
        capture = [] if kind in ("obstacles", "stairs") else None
        rollout, rows, _ = replay(
            source,
            specialist,
            control,
            schedule,
            folder,
            name,
            scene=path / "scene.xml",
            capture=capture,
        )
        metrics = asdict(rollout) | {
            "route_completed": route_completed(
                rows,
                goal_x_m=metadata["route_goal_x_m"],
                half_width_m=metadata["route_half_width_m"],
            )
        }
        if capture is not None:
            metrics["obstacle_clearance"] = asdict(capture[0])
        (folder / f"{name}.json").write_text(json.dumps(metrics, allow_nan=False) + "\n")
        report[name] = verdict(metrics)
    scores = {
        "scenes": report,
        "split": "development",
        "seed": 103,
        "passed": sum(case["pass"] for case in report.values()),
        "total": len(report),
    }
    (folder / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    return report


def main(fixture, output):
    torch.set_num_threads(4)
    source, control = load_policy(fixture / "source.pt")
    assert control.period_s == 0.02
    assert source.config.actor_history == "none" and not source.config.forward_height_probes_m
    actors = {"source": None}
    for label in ("flat-three", "student"):
        actor, actor_control = load_policy(fixture / f"{label}.pt")
        assert (
            actor_control == control and actor.config.actor_obs_size == source.config.actor_obs_size
        )
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[label] = actor
    vals = reverse_weight(torch.linspace(1.0, -1.0, 2001, dtype=torch.float64))
    assert vals[0] == 0 and vals[-1] == 1 and (vals.diff() >= 0).all()
    assert vals.diff().max() < 0.006
    flat, extra = schedules()
    scenes = output / "terrain" / "source" / "scenes"
    for name, (kind, overrides) in SCENES.items():
        generate_terrain(scenes / name, kind, "development", parameter_overrides=overrides)
    summary = {}
    for label, actor in actors.items():
        flat_report = score_routes(source, actor, control, flat.items(), output / "flat" / label)
        extra_report = score_routes(source, actor, control, extra, output / "extra" / label)
        terrain_report = score_terrain(source, actor, control, scenes, output / "terrain" / label)
        settling = {
            name: (STOP, motion, CommandSegment(6, 0, 0, 0)) for name, motion in MOTIONS.items()
        }
        for name, schedule in settling.items():
            replay(source, actor, control, schedule, output / "settling" / label, name)
        summary[label] = {
            "flat": [name for name, case in flat_report.items() if case["pass"]],
            "terrain": [name for name, case in terrain_report.items() if case["pass"]],
            "extra": [name for name, case in extra_report.items() if case["pass"]],
        }
        print(f"GO2_TERRAIN_REVERSE_BLEND {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
