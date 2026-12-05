"""Train one proprioceptive actor from a fixed teacher on Genesis rollouts."""

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import genesis as gs
import torch
from yaw_replay import MOTIONS, SCENES, STOP, YawBlend, flat_cases, replay

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.terrain import TerrainCurriculumConfig
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.policy import ReverseBlendPolicy
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import load_policy, save_policy

SEED = 1
ENVS = 16
ROUNDS = 4
UPDATES = 150
BATCH_SIZE = 256
LEARNING_RATE = 5e-5
FLAT_COMMANDS = (
    (0.50, 0, 0),
    (-0.50, 0, 0),
    (0, 0, 0.40),
    (0, 0, -0.40),
    (0, 0.25, 0),
    (0, -0.25, 0),
    (0, 0, 0.25),
    (0, 0, -0.25),
    (0.35, 0.18, 0.35),
    (-0.35, -0.18, -0.35),
    (0.20, -0.15, 0.25),
    (-0.20, 0.15, -0.25),
    (-0.30, 0, 0),
    (0.10, 0.07, 0.25),
    (-0.10, -0.07, -0.25),
    (-0.20, -0.15, 0.25),
)


def load_actors(fixture):
    terrain, control = load_policy(fixture / "terrain.pt")
    actors = {}
    for name in ("reverse", "turn-left", "turn-right"):
        actor, actor_control = load_policy(fixture / f"{name}.pt")
        assert actor_control == control
        assert actor.config.actor_obs_size == terrain.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[name] = actor
    assert control.period_s == 0.02
    scales = control.observation_scales.command
    base = ReverseBlendPolicy(terrain, actors["reverse"], scales[0]).eval()
    teacher = YawBlend(base, actors["turn-left"], actors["turn-right"], scales, 0.20)
    return teacher, control


def actor_batch(teacher, obs):
    # The scalar teacher is the implementation evaluated in #243.
    # Evaluate frozen actors as a batch, with the same bounded interpolation.
    scales = obs.new_tensor(teacher.command_scales)
    vx, vy, wz = (obs[:, :3] / scales).T
    progress = (-vx / 0.30).clamp(0, 1)
    reverse_weight = (progress.square() * (3 - 2 * progress)).unsqueeze(-1)
    reverse = torch.lerp(teacher.base.base(obs), teacher.base.reverse(obs), reverse_weight)
    yaw_progress = (wz.abs() / 0.40).clamp(0, 1)
    translation = (torch.hypot(vx, vy) / 0.20).clamp(0, 1)
    yaw_weight = (
        yaw_progress.square()
        * (3 - 2 * yaw_progress)
        * (1 - translation.square() * (3 - 2 * translation))
    ).unsqueeze(-1)
    yaw = torch.where(wz[:, None] > 0, teacher.left(obs), teacher.right(obs))
    return torch.lerp(reverse, yaw, yaw_weight)


@torch.no_grad()
def collect(env, driver, teacher, round_id, smoke):
    terrain = env.terrain
    terrain.level[:] = torch.tensor([0, 1, 2, 2], device=env.device).repeat_interleave(4)
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    env._reset(active)
    env.state = env._read_state()
    command_start = (4 * round_id) % len(FLAT_COMMANDS)
    flat_commands = env.commands.new_tensor(FLAT_COMMANDS[command_start : command_start + 4])
    flat = ~terrain.crossing
    scheduled = env.commands.new_zeros(env.commands.shape)
    all_obs, all_labels, all_kinds, all_post_stop = [], [], [], []
    completed = 0
    maximum_teacher_difference = 0.0
    flat_start, flat_end = (1, 3) if smoke else (40, 340)
    terrain_start, terrain_end = (1, 3) if smoke else (30, 380)
    for tick in range(4 if smoke else 430):
        scheduled.zero_()
        if flat_start <= tick < flat_end:
            scheduled[flat] = flat_commands
        if terrain_start <= tick < terrain_end:
            scheduled[~flat] = terrain.crossing_commands[~flat]
        env.commands.copy_(scheduled)
        obs, _ = env.observations()
        target = actor_batch(teacher, obs)
        assert torch.isfinite(obs[active]).all() and torch.isfinite(target[active]).all()
        if tick in (0, flat_start, 200):
            expected = torch.stack([teacher.actor_step(row, None)[0].tanh() for row in obs])
            teacher.trace.clear()
            teacher.previous_action = None
            difference = (target - expected).abs().max().item()
            assert difference <= 2e-5, difference
            maximum_teacher_difference = max(maximum_teacher_difference, difference)
        all_obs.append(obs[active].clone())
        all_labels.append(target[active].clone())
        all_kinds.append(terrain.kind[active])
        all_post_stop.append(flat[active] & (tick >= flat_end))
        transition = env.step(target if driver is teacher else driver(obs))
        done = transition.terminated | transition.truncated
        completed += (active & transition.truncated).sum().item()
        active &= ~done
        if not active.any():
            break
    obs, labels, kinds = tuple(torch.cat(parts) for parts in (all_obs, all_labels, all_kinds))
    assert len(obs) > 0
    return obs, labels, kinds, completed, maximum_teacher_difference, torch.cat(all_post_stop)


def train_actors(teacher, control, output, smoke):
    environment = VelocityTrackingConfig(friction_ratio=(1.0, 1.0))
    terrain = TerrainCurriculumConfig()
    provenance = {
        "seed": SEED,
        "num_envs": ENVS,
        "rounds": 2 if smoke else ROUNDS,
        "steps_per_round": 4 if smoke else 430,
        "updates_per_round": 2 if smoke else UPDATES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "device": "cpu",
        "flat_commands": FLAT_COMMANDS,
        "genesis_version": version("genesis-world"),
        "torch_version": torch.__version__,
        "control": asdict(control),
        "terrain": asdict(terrain),
        "environment": asdict(environment),
        "policy": asdict(teacher.base.base.config),
    }
    training = output / "training"
    training.mkdir()
    gs.init(backend=gs.cpu, seed=SEED, logging_level="error")
    try:
        env = Go2VelocityTracking(ENVS, control, environment, terrain, terrain_seed=SEED)
        provenance.update(courses=env.terrain.courses, physics=env.physics)
        (output / "config.json").write_text(json.dumps(provenance, indent=2) + "\n")
        initial = collect(env, teacher, teacher, 0, smoke)
        paths = {}
        for label in ("fixed", "student"):
            model = deepcopy(teacher.base.base).train()
            optimizer = torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
            generator = torch.Generator().manual_seed(SEED)
            obs_pool, labels_pool = [], []
            log = []
            for round_id in range(provenance["rounds"]):
                driver = model if label == "student" and round_id else teacher
                batch = collect(env, driver, teacher, round_id, smoke) if round_id else initial
                observations, labels, kinds, completions, difference = batch
                obs_pool.append(observations)
                labels_pool.append(labels)
                dataset = torch.cat(obs_pool), torch.cat(labels_pool)
                loss_history = []
                for _ in range(provenance["updates_per_round"]):
                    indices = torch.randint(len(dataset[0]), (BATCH_SIZE,), generator=generator)
                    predicted = model(dataset[0][indices])
                    loss = (predicted - dataset[1][indices]).square().mean()
                    assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    loss_history.append(loss.item())
                step = round_id + 1
                log.append(
                    {
                        "round": step,
                        "driver": "teacher" if driver is teacher else "student",
                        "samples_by_terrain": torch.bincount(kinds, minlength=4).tolist(),
                        "accumulated_samples": len(dataset[0]),
                        "crossings_or_timeouts": completions,
                        "teacher_batch_max_delta": difference,
                        "first_loss": loss_history[0],
                        "last_loss": loss_history[-1],
                    }
                )
                path = training / f"{label}-{step}.pt"
                save_policy(path, model, control)
                paths[f"{label}-{step}"] = path
                print(
                    f"GO2_GENESIS_UNIFIED {label} round {step}: {len(observations)} frames",
                    flush=True,
                )
            (training / f"{label}.json").write_text(json.dumps(log, indent=2) + "\n")
    finally:
        gs.destroy()
    return paths


def evaluate(teacher, control, paths, output, smoke):
    cases = flat_cases()
    for name in ("left", "right", "forward"):
        cases[name] = (STOP, MOTIONS[name], STOP)
    cases["restart"] = (STOP, MOTIONS["forward"], STOP, MOTIONS["forward"], STOP)
    cases["change-direction"] = (STOP, MOTIONS["right"], STOP, MOTIONS["left"], STOP)
    specs = SCENES
    if smoke:
        cases = {name: cases[name] for name in ("pure-standing-right-040", "backward")}
        specs = {"obstacles-55mm": SCENES["obstacles-55mm"]}
    labels = {"teacher": teacher}
    for label, path in paths.items():
        if not smoke and path.stem[-1] not in ("2", "4"):
            continue
        model, model_control = load_policy(path)
        assert model_control == control
        labels[label] = model
    report = {}
    scene_manifest = {}
    with TemporaryDirectory() as scratch:
        scenes = {}
        for name, (kind, parameters) in specs.items():
            folder = Path(scratch) / name
            scene = generate_terrain(folder, kind, "development", parameter_overrides=parameters)
            metadata = json.loads((folder / "terrain.json").read_text())
            schedule = json.loads((folder / "regular.json").read_text())
            scenes[name] = scene, metadata, tuple(CommandSegment(**item) for item in schedule)
            scene_manifest[name] = {"metadata": metadata, "schedule": schedule}
        for label, model in labels.items():
            folder = output / label
            folder.mkdir()
            results = {}
            for name, schedule in cases.items():
                policy = fresh_policy(model, teacher)
                results[name] = replay(policy, control, schedule, folder / name)
            for name, (scene, metadata, schedule) in scenes.items():
                policy = fresh_policy(model, teacher)
                results[f"terrain-{name}"] = replay(
                    policy,
                    control,
                    schedule,
                    folder / f"terrain-{name}",
                    scene=scene,
                    metadata=metadata,
                )
            report[label] = results
            print(f"GO2_GENESIS_UNIFIED {label}: {len(results)} MuJoCo replays", flush=True)
    definitions = {
        "flat": {
            name: [asdict(segment) for segment in schedule] for name, schedule in cases.items()
        },
        "terrain": scene_manifest,
    }
    (output / "scenes.json").write_text(json.dumps(definitions, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def fresh_policy(model, teacher):
    if model is teacher:
        return YawBlend(teacher.base, teacher.left, teacher.right, teacher.command_scales, 0.20)
    return YawBlend(model, teacher.left, teacher.right, teacher.command_scales, None)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    teacher, control = load_actors(args.fixture)
    args.output.mkdir()
    paths = train_actors(teacher, control, args.output, args.smoke)
    evaluate(teacher, control, paths, args.output, args.smoke)


if __name__ == "__main__":
    main(sys.argv[1:])
