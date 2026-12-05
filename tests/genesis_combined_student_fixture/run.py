"""Train ordinary Go2 checkpoints from matched Genesis teacher labels."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import genesis as gs
import torch
from batched_teacher import BatchedTeacher, verify_against_scalar
from collection import evaluate
from combined_source import CombinedActor, combination_cases
from local_replay import extra_cases, load_bundle
from rollout import collect_rollouts
from startup_replay import StartupStopActor
from stop_replay import LONG_STOP, ReplayVideo, development_cases
from yaw_range import RangeYaw, range_cases

from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
from go2_stride.genesis.terrain import TerrainCurriculumConfig
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.eval import main as evaluate_checkpoint
from go2_stride.rl.policy import ActorCritic, initialize_window_from_mlp, load_policy, save_policy

SEED = 1
HISTORY = 13
BATCH = 192
ROUNDS = 3
UPDATES = 240
LEARNING_RATE = 0.0001


def load_teacher(fixture):
    stop, control = load_bundle(fixture / "narrow.pt")
    actors = []
    for name in ("turn-left", "turn-right", "source-300"):
        actor, actor_control = load_policy(fixture / f"{name}.pt")
        assert actor_control == control and actor.config.actor_history == "none"
        actors.append(actor)
    left, right, combined = actors
    standing = StartupStopActor(stop, control.period_s, 0.0).eval()
    yaw = RangeYaw(standing, left, right, control, 0.30).eval()
    teacher = BatchedTeacher(standing, left, right, control, combined=combined)
    scalar = CombinedActor(yaw, combined, control).eval()
    return stop.base, control, teacher, scalar


def parity_probe(teacher, scalar, obs, generator):
    count = 6
    frame = torch.randn(count, obs, generator=generator) * 0.25
    zero = torch.zeros(count, 3)
    move = torch.tensor(
        [
            (0.35, 0.18, 0.35),
            (-0.35, -0.18, -0.35),
            (-0.5, 0, 0),
            (0, 0, -0.30),
            (0, 0, -0.35),
            (0, 0.01, 0.045),
        ]
    )
    return verify_against_scalar(teacher, scalar, frame, [zero] * 3 + [move] + [zero] * 16 + [move])


def make_students(start):
    window_config = replace(
        start.config,
        actor_history="window",
        history_size=HISTORY,
        window_hidden_sizes=start.config.hidden_sizes,
    )
    window = ActorCritic(window_config)
    initialize_window_from_mlp(window.actor, start.actor)
    window.critic.load_state_dict(start.critic.state_dict())
    window.log_std.data.copy_(start.log_std.detach())
    if start.actor_normalizer is not None:
        window.actor_normalizer.load_state_dict(start.actor_normalizer.state_dict())
        window.critic_normalizer.load_state_dict(start.critic_normalizer.state_dict())
    return {"frame": deepcopy(start).eval(), "window": window.eval()}


def training_schedules(smoke):
    standard = development_cases()
    standard.update(extra_cases(smoke))
    standard.update(range_cases(smoke))
    standard.update(combination_cases(smoke))
    names = (
        "backward",
        "backward-after-forward",
        "combined-forward",
        "combined-backward",
        "pure-standing-right-040",
        "pure-after-backward-right-350",
        "pure-standing-right-025",
        "right-040-restart",
        "pure-after-forward-left-040",
        "left",
        "right",
        "forward",
        "full-three-axis-positive",
        "full-three-axis-negative",
        "combined-forward-after-backward",
        "combined-backward-after-backward",
    )
    flat = {route: standard[route] for route in names if route in standard}
    crossing = (CommandSegment(0.6, 0, 0, 0), CommandSegment(6.4, 0.5, 0, 0), LONG_STOP)
    terrain = {f"course-{index}": crossing for index in range(16)}
    return flat, terrain


def prepare(batch, control, terrain):
    frames, labels, valid, armed = batch
    prefix = frames.new_zeros((HISTORY - 1, *frames.shape[1:]))
    padded = torch.cat((prefix, frames), dim=0)
    windows = padded.unfold(0, HISTORY, 1).movedim(-1, -2)[valid]
    scaled = windows[:, -1, :3]
    commands = scaled / scaled.new_tensor(control.observation_scales.command)
    vx, vy, wz = commands.T
    moving = commands.ne(0).any(-1)
    groups = torch.zeros(len(windows), dtype=torch.long)
    groups[~moving] = 1
    groups[~moving & armed[valid]] = 2
    groups[moving & (vx <= -0.10)] = 3
    groups[moving & (vx == 0) & (vy == 0) & (wz < 0)] = 4
    groups[moving & commands.ne(0).all(-1)] = 5
    if terrain:
        groups[:] = 6
    return windows, labels[valid], groups


def train(students, data, optimizers, generator, updates):
    windows, targets, groups = (torch.cat(parts) for parts in zip(*data, strict=True))
    pools = [torch.where(groups == number)[0] for number in range(7)]
    pools = [pool for pool in pools if len(pool)]
    assert pools and torch.isfinite(windows).all() and torch.isfinite(targets).all()
    selected_counts = torch.zeros(7, dtype=torch.long)
    digest = sha256()
    slots = BATCH // len(pools)
    for _ in range(updates):
        selected = torch.cat(
            [pool[torch.randint(len(pool), (slots,), generator=generator)] for pool in pools]
        )
        selected_counts += torch.bincount(groups[selected], minlength=7)
        digest.update(selected.numpy().tobytes())
        batch = windows[selected]
        target = targets[selected]
        for name, model in students.items():
            current, state = batch[:, -1], batch[:, :-1] if name == "window" else None
            predicted, _ = model.actor_step(current, state)
            loss = (predicted.tanh() - target).square().mean()
            assert torch.isfinite(loss)
            optimizers[name].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[name].step()
    group_errors = {}
    with torch.no_grad():
        for name, model in students.items():
            predicted, _ = model.actor_step(
                windows[:, -1], windows[:, :-1] if name == "window" else None
            )
            error = (predicted.tanh() - targets).square().mean(dim=1)
            group_errors[name] = [
                error[groups == n].mean().sqrt().item() if (groups == n).any() else None
                for n in range(7)
            ]
    return {
        "samples": torch.bincount(groups, minlength=7).tolist(),
        "selected": selected_counts.tolist(),
        "indices_sha256": digest.hexdigest(),
        "normalized_action_rmse": group_errors,
    }


def explicit_evaluation(checkpoint, output):
    spec = [asdict(CommandSegment(0.2, 0, 0, -0.35)), asdict(CommandSegment(0.2, 0, 0, 0))]
    schedule = output / "entry-schedule.json"
    schedule.write_text(json.dumps(spec) + "\n")
    for name, path in checkpoint.items():
        metrics = output / f"entry-{name}.json"
        trace = output / f"entry-{name}.csv"
        assert (
            evaluate_checkpoint(
                [
                    str(path),
                    "--schedule",
                    str(schedule),
                    "--metrics-out",
                    str(metrics),
                    "--trajectory-out",
                    str(trace),
                ]
            )
            == 0
        )
        outcome = json.loads(metrics.read_text())
        assert outcome["finite"] and outcome["completed_steps"] > 0


def main(fixture, output, smoke):
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    start, control, teacher, scalar = load_teacher(fixture)
    error = parity_probe(teacher, scalar, start.config.actor_obs_size, generator)
    students = make_students(start)
    flat, terrain = training_schedules(smoke)
    output.mkdir()
    weights = output / "training"
    weights.mkdir()
    optimizer = {
        name: torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
        for name, model in students.items()
    }
    config = VelocityTrackingConfig(episode_s=25.0, friction_ratio=(1.0, 1.0))
    course_config = TerrainCurriculumConfig()
    training_log, samples = [], []
    gs.init(backend=gs.cpu, seed=SEED, logging_level="error")
    try:
        flat_env = Go2VelocityTracking(len(flat), control, config)
        terrain_env = Go2VelocityTracking(
            len(terrain), control, config, course_config, terrain_seed=SEED
        )
        terrain_levels = [0] * 4 + [1] * 4 + [2] * 8
        for round_no in range(1, (1 if smoke else ROUNDS) + 1):
            drivers = [None] if round_no == 1 else list(students.values())
            for driver in drivers:
                samples.append(
                    prepare(
                        collect_rollouts(flat_env, teacher, flat, smoke, driver), control, False
                    )
                )
                samples.append(
                    prepare(
                        collect_rollouts(
                            terrain_env, teacher, terrain, smoke, driver, terrain_levels
                        ),
                        control,
                        True,
                    )
                )
            record = train(students, samples, optimizer, generator, 2 if smoke else UPDATES)
            training_log.append({"round": round_no, **record})
            final = {name: weights / f"{name}-{round_no}.pt" for name in students}
            for name, path in final.items():
                save_policy(path, students[name], control)
            print(
                f"GO2_COMBINED_STUDENT round {round_no}: {sum(record['samples'])} labelled frames",
                flush=True,
            )
        courses = terrain_env.terrain.courses
    finally:
        gs.destroy()

    report = {
        "seed": SEED,
        "history_frames": HISTORY,
        "teacher_parity_max": error,
        "learning_rate": LEARNING_RATE,
        "updates_per_round": 2 if smoke else UPDATES,
        "batch_limit": BATCH,
        "environment": asdict(config),
        "terrain": courses,
        "terrain_levels": terrain_levels,
        "flat_schedules": {k: [asdict(seg) for seg in v] for k, v in flat.items()},
        "terrain_schedule": [asdict(seg) for seg in next(iter(terrain.values()))],
        "control": asdict(control),
        "rounds": training_log,
    }
    (output / "config.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    explicit_evaluation(final, output)
    models = {"teacher": scalar}
    models.update({name: load_policy(path)[0] for name, path in final.items()})
    protocols = extra_cases(smoke) | combination_cases(smoke) | range_cases(smoke)
    videos = (
        ()
        if smoke
        else {(name, route) for name in students for route in ("forward", "terrain-obstacles-55mm")}
    )
    with patch("go2_stride.mujoco.eval.FollowVideo", ReplayVideo):
        evaluate(models, control, output, smoke, extra_flat=protocols, record_routes=videos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
