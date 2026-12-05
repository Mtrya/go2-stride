"""Train matched Go2 actors with learned or nominal Genesis post-stop targets."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import genesis as gs
import torch
from stop_replay import SCENES, StopTarget, development_cases, replay
from stratified import STOP_QUOTA, command_groups, motion_rmse, prioritize
from unified_replay import (
    BATCH_SIZE,
    ENVS,
    LEARNING_RATE,
    SEED,
    UPDATES,
    actor_batch,
    collect,
    load_actors,
)

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.terrain import TerrainCurriculumConfig
from go2_stride.interface import ACTION_SIZE
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import load_policy, save_policy

ARMS = ("learned", "nominal")
STOP_TICKS = 12
ROUNDS = 4


def flat_routes(round_id):
    prefix = "pure-standing-"
    batches = (
        (prefix + "right-040", "backward", "right-040-restart", "backward-restart"),
        (prefix + "right-025", "backward-lower", prefix + "left-040", "forward"),
        ("pure-after-forward-right-040", "pure-after-backward-right-040", "left", "right"),
        ("combined-forward", "combined-backward", "combined-low-forward", "combined-low-backward"),
    )
    return batches[round_id]


def schedule_tensor(names, smoke):
    routes = development_cases()
    commands = []
    for name in names:
        schedule = routes[name]
        count = [round(seg.duration_s / 0.02) for seg in schedule]
        if smoke:
            count = [2] * len(schedule)
        command = [
            [segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s]
            for segment, steps in zip(schedule, count, strict=True)
            for _ in range(steps)
        ]
        commands.append(command)
    limit = max(map(len, commands))
    return (
        torch.as_tensor([path + [[0, 0, 0]] * (limit - len(path)) for path in commands]),
        torch.tensor([len(path) for path in commands]),
    )


@torch.no_grad()
def paired_rollout(env, teacher, names, driver, smoke):
    commands, lengths = schedule_tensor(names, smoke)
    n = len(names)
    alive = torch.ones(n, dtype=torch.bool)
    seen_motion = torch.zeros_like(alive)
    stop_age = torch.zeros_like(lengths)
    action_at_stop = torch.zeros(n, ACTION_SIZE)
    samples = []
    traces = [[] for _ in names]
    original_reset = env._reset
    original_reset(alive)
    env.state = env._read_state()

    def snapshot(done):
        nonlocal velocity, contacts, base_pos
        state = env.state
        velocity = torch.cat((state.base_velocity[:, :2], state.base_omega[:, 2:3]), dim=1)
        base_pos = state.base_pos.clone()
        force = env.robot.get_links_net_contact_force()
        contacts = force[:, env.feet, 2] > 1.0
        original_reset(done)

    env._reset = snapshot
    velocity = contacts = base_pos = None
    try:
        for tick, command in enumerate(commands.transpose(0, 1)):
            alive &= tick < lengths
            if not torch.any(alive):
                break
            env.commands.copy_(command)
            obs, _ = env.observations()
            learned = actor_batch(teacher, obs)
            moving = command.ne(0).any(dim=1)
            seen_motion |= moving
            stopping = seen_motion & ~moving
            new_stop = stopping & (stop_age == 0)
            action_at_stop[new_stop] = obs[new_stop, -ACTION_SIZE:]
            progress = (stop_age / STOP_TICKS).clamp(0, 1)
            weight = progress.square() * (3 - 2 * progress)
            target = action_at_stop * (1 - weight[:, None])
            nominal = torch.where(stopping[:, None], target, learned)
            stop_age = torch.where(stopping, stop_age + 1, 0)
            samples.append((obs[alive], learned[alive], nominal[alive], stop_age[alive]))
            applied = learned if driver == "learned" else nominal
            transition = env.step(applied)
            for i in alive.nonzero().flatten().tolist():
                traces[i].append(
                    {
                        "command": command[i].tolist(),
                        "base_pos_m": base_pos[i].tolist(),
                        "velocity": velocity[i].tolist(),
                        "contacts": contacts[i].tolist(),
                        "previous_action": obs[i, -ACTION_SIZE:].tolist(),
                        "action": applied[i].tolist(),
                        "terminated": transition.terminated[i].item(),
                    }
                )
            alive &= ~(transition.terminated | transition.truncated)
    finally:
        env._reset = original_reset
    return list(zip(*samples, strict=True)), dict(zip(names, traces, strict=True))


def collect_pool(teacher, control, output, rounds, smoke, *, include_terrain_mask=False):
    config = VelocityTrackingConfig(episode_s=24.0, friction_ratio=(1.0, 1.0))
    gs.init(backend=gs.cpu, seed=SEED, logging_level="error")
    try:
        terrain = Go2VelocityTracking(
            ENVS,
            control,
            VelocityTrackingConfig(friction_ratio=(1.0, 1.0)),
            TerrainCurriculumConfig(),
            terrain_seed=SEED,
        )
        common = [collect(terrain, teacher, teacher, i, smoke) for i in range(rounds)]
    finally:
        gs.destroy()
    gs.init(backend=gs.cpu, seed=SEED, logging_level="error")
    try:
        flat = Go2VelocityTracking(4, control, config)
        batches = []
        all_traces = []
        for i, batch in enumerate(common):
            reference, left = paired_rollout(flat, teacher, flat_routes(i), ARMS[0], smoke)
            intervention, right = paired_rollout(flat, teacher, flat_routes(i), ARMS[1], smoke)
            for name, baseline in left.items():
                observed_motion = False
                prefix = 0
                for row in baseline:
                    moving = any(row["command"])
                    if observed_motion and not moving:
                        break
                    observed_motion |= moving
                    prefix += 1
                assert observed_motion and prefix > 0
                assert baseline[:prefix] == right[name][:prefix], name
            base_obs, base_target, kind, _, _, post_stop = batch
            extra_obs, learned, nominal, age = [
                torch.cat((*learned_parts, *nominal_parts))
                for learned_parts, nominal_parts in zip(reference, intervention, strict=True)
            ]
            retained = ~post_stop
            merged_obs = torch.cat((base_obs[retained], extra_obs))
            goals = {
                arm: torch.cat((base_target[retained], target))
                for arm, target in zip(ARMS, (learned, nominal), strict=True)
            }
            combined_age = torch.cat((torch.zeros_like(kind[retained], dtype=torch.long), age))
            assert torch.equal(
                goals["learned"][combined_age == 0], goals["nominal"][combined_age == 0]
            )
            assert (goals["nominal"][combined_age > STOP_TICKS] == 0).all()
            terrain_counts = torch.bincount(kind[retained]).tolist()
            original = (merged_obs, goals, combined_age, terrain_counts)
            if include_terrain_mask:
                terrain_mask = torch.cat(
                    (kind[retained] != 0, torch.zeros(len(extra_obs), dtype=torch.bool))
                )
                original += (terrain_mask,)
            batches.append(original)
            all_traces.append({"round": i + 1, "learned": left, "nominal": right})
    finally:
        gs.destroy()
    (output / "genesis-paired.json").write_text(
        json.dumps(all_traces, separators=(",", ":"), allow_nan=False) + "\n"
    )
    (output / "config.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "rounds": rounds,
                "control": asdict(control),
                "batch_size": BATCH_SIZE,
                "updates_per_round": 2 if smoke else UPDATES,
                "learning_rate": LEARNING_RATE,
                "genesis": version("genesis-world"),
                "torch": torch.__version__,
                "mujoco": version("mujoco"),
                "flat_environment": asdict(config),
                "stop_ticks": STOP_TICKS,
                "flat_commands": [flat_routes(i) for i in range(rounds)],
                "shared_original_rows_by_terrain": [b[3] for b in batches],
            },
            indent=2,
        )
        + "\n"
    )
    return batches


def train(start, control, output, batches, smoke):
    models = {arm: deepcopy(start).train() for arm in ARMS}
    optimizers = {
        arm: torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
        for arm, model in models.items()
    }
    general, movement, stopping = [torch.Generator().manual_seed(SEED + i) for i in range(3)]
    training = output / "training"
    training.mkdir()
    retained = {"start": start}
    log = []
    for step in range(1, len(batches) + 1):
        pool = batches[:step]
        obs = torch.cat([batch[0] for batch in pool])
        ages = torch.cat([batch[2] for batch in pool])
        goals = {arm: torch.cat([batch[1][arm] for batch in pool]) for arm in ARMS}
        masks = command_groups(obs, ages > 0)
        groups = [mask.nonzero().flatten() for mask in masks]
        digest = sha256()
        sampled = torch.zeros(len(groups), dtype=torch.long)
        with torch.no_grad():
            label_diff = (goals["learned"] - goals["nominal"]).abs().amax(1)
            assert (label_diff[ages == 0] == 0).all() and (label_diff[ages > 0] > 0).any()
        for _ in range(2 if smoke else UPDATES):
            indices = torch.randint(len(obs), (BATCH_SIZE,), generator=general)
            prioritize(indices, movement, groups)
            stop = groups[2]
            indices[64 : 64 + STOP_QUOTA] = stop[
                torch.randint(len(stop), (STOP_QUOTA,), generator=stopping)
            ]
            digest.update(indices.numpy().tobytes())
            sampled += torch.stack([mask[indices].sum() for mask in masks])
            for arm, model in models.items():
                loss = (model(obs[indices]) - goals[arm][indices]).square().mean()
                assert torch.isfinite(loss)
                optimizers[arm].zero_grad(set_to_none=True)
                loss.backward()
                optimizers[arm].step()
        stats = {}
        for arm, model in models.items():
            with torch.no_grad():
                stats[arm] = motion_rmse(model, obs, goals[arm], masks, control.action_scale_rad)
                errors = (model(obs) - goals[arm]).square().mean(dim=1)
                for name, group in (
                    ("first_second", (ages > 0) & (ages <= 50)),
                    ("after_one_second", ages > 50),
                ):
                    stats[arm][name] = (
                        errors[group].mean().sqrt().item() * control.action_scale_rad
                        if group.any()
                        else None
                    )
            name = f"{arm}-{step}"
            save_policy(training / f"{name}.pt", model, control)
            if step in (2, 4):
                retained[name] = deepcopy(model).eval()
        log.append(
            {
                "round": step,
                "indices_sha256": digest.hexdigest(),
                "pool": [len(group) for group in groups],
                "sampled": sampled.tolist(),
                "rmse": stats,
            }
        )
        print(
            f"GO2_GENESIS_NOMINAL round {step}; shared sample counts {sampled.tolist()}", flush=True
        )
    (training / "log.json").write_text(json.dumps(log, indent=2) + "\n")
    return retained


def evaluate(models, control, output, smoke, *, extra_flat=None, record_routes=()):
    flat = development_cases()
    specs = SCENES
    if smoke:
        flat = {name: flat[name] for name in ("pure-standing-right-040", "right-040-restart")}
        specs = {"obstacles-55mm": specs["obstacles-55mm"]}
    if extra_flat:
        assert flat.keys().isdisjoint(extra_flat)
        flat.update(extra_flat)
    schedules = {name: [asdict(segment) for segment in route] for name, route in flat.items()}
    metadata_by_route = {}
    results = {}
    with TemporaryDirectory() as temp:
        routes = {name: (None, None, schedule) for name, schedule in flat.items()}
        for name, (kind, parameters) in specs.items():
            folder = Path(temp) / name
            scene = generate_terrain(folder, kind, "development", parameter_overrides=parameters)
            metadata = json.loads((folder / "terrain.json").read_text())
            regular = json.loads((folder / "regular.json").read_text())
            for suffix, duration in (("", 1.0), ("-6s", 6.0)):
                key = f"terrain-{name}{suffix}"
                schedule = [*regular[:-1], regular[-1] | {"duration_s": duration}]
                routes[key] = scene, metadata, tuple(CommandSegment(**seg) for seg in schedule)
                schedules[key] = schedule
                metadata_by_route[key] = metadata
        for arm, model in models.items():
            arm_results = results[arm] = {}
            for name, (scene, metadata, schedule) in routes.items():
                arm_results[name] = replay(
                    StopTarget(model, 0),
                    control,
                    schedule,
                    output / arm / name,
                    scene=scene,
                    metadata=metadata,
                    video_out=(
                        output / arm / f"{name}.mp4" if (arm, name) in record_routes else None
                    ),
                )
            print(f"GO2_GENESIS_NOMINAL {arm}: {len(arm_results)} MuJoCo replays", flush=True)
    manifest = {"commands": schedules, "period_s": control.period_s, "terrain": metadata_by_route}
    (output / "scenes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main(fixture, output, smoke):
    torch.set_num_threads(4)
    teacher, control = load_actors(fixture)
    start, start_control = load_policy(fixture / "stop-stratified-2.pt")
    assert start_control == control
    assert start.config.actor_history == "none" and not start.config.forward_height_probes_m
    output.mkdir()
    batches = collect_pool(teacher, control, output, 2 if smoke else ROUNDS, smoke)
    evaluate(train(start, control, output, batches, smoke), control, output, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
