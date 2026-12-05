"""Compare a yaw/reverse baseline with two continuous reverse-combination overlays."""

import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from yaw_replay import MOTIONS, SCENES, STOP, YawBlend, flat_cases, replay, smoothstep

from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.policy import ReverseBlendPolicy
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import load_policy

SATURATIONS = {"base": None, "gain-030": 0.30, "gain-015": 0.15}


class ReverseCombination(torch.nn.Module):
    def __init__(self, baseline, specialist, scales, saturation):
        super().__init__()
        self.baseline = baseline
        self.specialist = specialist
        self.config = baseline.config
        self.scales = scales
        self.saturation = saturation
        self.trace = []

    def initial_actor_state(self):
        return None

    def actor_step(self, obs, state):
        weight = 0.0
        if self.saturation is not None:
            vx, vy, wz = (value / scale for value, scale in zip(obs[:3].tolist(), self.scales))
            weight = (
                smoothstep(-vx / self.saturation)
                * smoothstep(abs(vy) / 0.15)
                * smoothstep(abs(wz) / 0.25)
            )
        self.trace.append(weight)
        if weight == 0.0:
            return self.baseline.actor_step(obs, state)
        mean, _ = self.specialist.actor_step(obs, state)
        if weight == 1.0:
            return mean, None
        baseline, _ = self.baseline.actor_step(obs, state)
        action = baseline.tanh().lerp(mean.tanh(), weight)
        epsilon = torch.finfo(action.dtype).eps
        return action.clamp(-1 + epsilon, 1 - epsilon).atanh(), None


def cases():
    protocols = flat_cases()
    for name in ("combined-backward", "combined-low-backward"):
        protocols[f"{name}-after-forward"] = (
            STOP,
            MOTIONS["forward"],
            STOP,
            protocols[name][-2],
            STOP,
        )
        protocols[f"{name}-after-backward"] = (
            STOP,
            MOTIONS["backward"],
            STOP,
            protocols[name][-2],
            STOP,
        )
    for label, vx, vy, wz in (
        ("low-left-left", -0.20, 0.15, 0.25),
        ("low-right-right", -0.20, -0.15, -0.25),
        ("low-right-left", -0.20, -0.15, 0.25),
        ("slow-left-right", -0.10, 0.07, -0.25),
    ):
        protocols[f"combined-{label}"] = (STOP, CommandSegment(6, vx, vy, wz), STOP)
    protocols["combined-to-reverse"] = (
        STOP,
        CommandSegment(3, -0.20, 0.15, -0.25),
        MOTIONS["backward"],
        STOP,
    )
    return protocols


def save_weights(path, overlay, policy):
    # The yaw gate may fully skip the base. In that case there is no combination effect.
    actual = iter(overlay.trace)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("yaw_weight", "combination_weight", "effective_combination_weight"))
        for yaw, _ in policy.trace:
            combo = next(actual) if yaw < 1 else 0.0
            writer.writerow((yaw, combo, (1 - yaw) * combo))
        assert next(actual, None) is None


def main(fixture, output, smoke=False):
    torch.set_num_threads(4)
    terrain, control = load_policy(fixture / "terrain.pt")
    actors = {}
    for label in ("reverse", "turn-left", "turn-right", "flat-three"):
        actor, config = load_policy(fixture / f"{label}.pt")
        assert config == control
        assert actor.config.actor_obs_size == terrain.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[label] = actor
    assert control.period_s == 0.02
    scales = control.observation_scales.command
    baseline = ReverseBlendPolicy(terrain, actors["reverse"], scales[0]).eval()
    protocols = cases()
    scene_specs = SCENES
    if smoke:
        protocols = {
            key: protocols[key] for key in ("combined-low-backward", "pure-standing-right-040")
        }
        scene_specs = {"obstacles-55mm": SCENES["obstacles-55mm"]}
    output.mkdir()
    definitions = output / "definitions"
    definitions.mkdir()
    (definitions / "flat.json").write_text(
        json.dumps(
            {name: [vars(segment) for segment in schedule] for name, schedule in protocols.items()},
            indent=2,
        )
        + "\n"
    )
    result = {}
    with TemporaryDirectory() as scratch:
        scenes = {}
        for name, (kind, overrides) in scene_specs.items():
            folder = Path(scratch) / name
            scene = generate_terrain(folder, kind, "development", parameter_overrides=overrides)
            metadata = json.loads((folder / "terrain.json").read_text())
            data = json.loads((folder / "regular.json").read_text())
            name = f"terrain-{name}"
            (definitions / f"{name}.json").write_text(
                json.dumps({"metadata": metadata, "schedule": data}, indent=2) + "\n"
            )
            scenes[name] = scene, metadata, tuple(CommandSegment(**values) for values in data)
        for variant, saturation in SATURATIONS.items():
            folder = output / variant
            folder.mkdir()
            report = {}
            for name, schedule in {
                **protocols,
                **{name: value[2] for name, value in scenes.items()},
            }.items():
                scene, metadata, _ = scenes.get(name, (None, None, None))
                overlay = ReverseCombination(baseline, actors["flat-three"], scales, saturation)
                policy = YawBlend(overlay, actors["turn-left"], actors["turn-right"], scales, 0.20)
                report[name] = replay(
                    policy, control, schedule, folder / name, scene=scene, metadata=metadata
                )
                save_weights(folder / f"{name}-weights.csv", overlay, policy)
            result[variant] = report
            print(f"GO2_REVERSE_COMBINATION {variant}: {len(report)} routes", flush=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--smoke" in sys.argv[3:])
