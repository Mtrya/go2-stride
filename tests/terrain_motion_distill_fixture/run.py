"""Distill the verified target movements and test reference-action preservation."""

import json
import sys
from bisect import bisect_right
from pathlib import Path

import torch

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from evaluate import evaluate  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP, score_segments  # noqa: E402

LABEL_TEACHERS = {
    "backward": "flat-three",
    "backward-lower": "flat-three",
    "backward-after-forward": "flat-three",
    "left": "flat-three",
    "left-after-forward": "flat-four",
}
SEED = 1
LEARNING_RATE = 5e-5
BATCH_SIZE = 128
SAVES = (100, 250, 500)


def cases():
    for name, low in (
        ("backward", CommandSegment(6, -0.30, 0, 0)),
        ("left", CommandSegment(6, 0, 0.18, 0)),
    ):
        main = MOTIONS[name]
        yield name, (STOP, main, STOP), 1
        yield f"{name}-lower", (STOP, low, STOP), 1
        yield f"{name}-after-forward", (STOP, MOTIONS["forward"], STOP, main, STOP), 3


class Collector(torch.nn.Module):
    def __init__(self, source, boundaries, teacher=None, teacher_stage=None):
        super().__init__()
        self.source = source
        self.teacher = teacher
        self.config = source.config
        self.boundaries = boundaries
        self.teacher_stage = teacher_stage
        self.tick = 0
        self.teacher_rows = []
        self.source_rows = []

    def initial_actor_state(self):
        return self.source.initial_actor_state()

    def actor_step(self, obs, state):
        stage = bisect_right(self.boundaries, self.tick)
        use_teacher = stage == self.teacher_stage
        policy = self.teacher if use_teacher else self.source
        mean, next_state = policy.actor_step(obs, state)
        bucket = self.teacher_rows if use_teacher else self.source_rows
        bucket.append((obs.clone(), mean.tanh()))
        self.tick += 1
        return mean, next_state


def pack(rows):
    obs, targets = zip(*rows, strict=True)
    return torch.stack(obs), torch.stack(targets)


def collect(source, teachers, control, scenes, output):
    groups = {"backward": [], "left": [], "preserve": []}
    evidence = {}
    for name, schedule, target_stage in cases():
        if name not in LABEL_TEACHERS:
            continue
        steps = [step_count(segment.duration_s, control.period_s) for segment in schedule]
        limits = [sum(steps[: i + 1]) for i in range(len(steps))]
        teacher_name = LABEL_TEACHERS[name]
        collector = Collector(source, limits, teachers[teacher_name], target_stage)
        feet = []
        rollout, samples = evaluate_policy_in_mujoco(
            collector, control, schedule, foot_samples=feet
        )
        complete = rollout.finite and not rollout.fell and len(samples) == sum(steps)
        segments = score_segments(samples, feet, schedule, control.period_s, complete)
        save_trajectory_csv(output / f"{name}.csv", samples)
        save_foot_trajectory_csv(output / f"{name}-feet.csv", feet)
        accepted = segments[target_stage]["pass"]
        if accepted:
            assert len(collector.teacher_rows) == steps[target_stage]
            groups[name.split("-", 1)[0]].extend(collector.teacher_rows)
        evidence[name] = {
            "teacher": teacher_name,
            "accepted": accepted,
            "fell": rollout.fell,
            "target": segments[target_stage],
            "after_stop": segments[-1],
        }
    (output / "eligibility.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    if not groups["backward"] or not groups["left"]:
        return evidence, None

    for name, motion in MOTIONS.items():
        collector = Collector(source, ())
        if name in {"backward", "left"}:
            continue
        rollout, _ = evaluate_policy_in_mujoco(collector, control, (STOP, motion, STOP))
        assert rollout.finite
        groups["preserve"].extend(collector.source_rows)
    for scene in sorted(scenes.iterdir()):
        schedule = tuple(
            CommandSegment(**stage) for stage in json.loads((scene / "regular.json").read_text())
        )
        collector = Collector(source, ())
        rollout, _ = evaluate_policy_in_mujoco(
            collector, control, schedule, scene_path=scene / "scene.xml"
        )
        assert rollout.finite
        groups["preserve"].extend(collector.source_rows)
    print(f"GO2_TERRAIN_MOTION label eligibility {evidence.keys()}", flush=True)
    return evidence, {key: pack(rows) for key, rows in groups.items()}


def loss(model, data, indices=None):
    obs, label = data
    if indices is not None:
        obs, label = obs[indices], label[indices]
    mean, _ = model.actor_step(obs, None)
    return (mean.tanh() - label).square().mean()


def train(source_path, directory, datasets, keep_reference):
    model, control = load_policy(source_path)
    optimiser = torch.optim.Adam(model.actor.parameters(), lr=LEARNING_RATE)
    generators = {name: torch.Generator().manual_seed(SEED + i) for i, name in enumerate(datasets)}
    directory.mkdir()
    for step in range(1, SAVES[-1] + 1):
        losses = {}
        for name, data in datasets.items():
            if name == "preserve" and not keep_reference:
                continue
            indices = torch.randint(len(data[0]), (BATCH_SIZE,), generator=generators[name])
            losses[name] = loss(model, data, indices)
        objective = 0.5 * (losses["backward"] + losses["left"])
        if keep_reference:
            objective = objective + losses["preserve"]
        optimiser.zero_grad(set_to_none=True)
        objective.backward()
        optimiser.step()
        if step in SAVES:
            with torch.no_grad():
                errors = {name: loss(model, data).sqrt().item() for name, data in datasets.items()}
            checkpoint = directory / f"policy-{step:04d}.pt"
            save_policy(checkpoint, model, control)
            yield checkpoint, errors


def verify_extra(checkpoint, folder):
    policy, control = load_policy(checkpoint)
    folder.mkdir(parents=True)
    metrics = {}
    for name, schedule, target_stage in cases():
        feet = []
        rollout, samples = evaluate_policy_in_mujoco(policy, control, schedule, foot_samples=feet)
        complete = rollout.finite and not rollout.fell and len(samples) == rollout.total_steps
        segments = score_segments(samples, feet, schedule, control.period_s, complete)
        save_trajectory_csv(folder / f"{name}.csv", samples)
        save_foot_trajectory_csv(folder / f"{name}-feet.csv", feet)
        metrics[name] = {"fell": rollout.fell, "segments": segments, "target_stage": target_stage}
    (folder / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def main(fixture, output):
    torch.set_num_threads(4)
    for folder in ("flat", "terrain", "demonstrations"):
        (output / folder).mkdir(parents=True)
    source_path = fixture / "source.pt"
    source, control = load_policy(source_path)
    teachers = {}
    for label in ("flat-three", "flat-four"):
        teacher, teacher_control = load_policy(fixture / f"{label}.pt")
        assert (
            teacher_control == control
            and teacher.config.actor_obs_size == source.config.actor_obs_size
        )
        teachers[label] = teacher
    for policy in (source, *teachers.values()):
        assert policy.config.actor_history == "none" and not policy.config.forward_height_probes_m
    summary = {"source": evaluate(source_path, output, "source")}
    verify_extra(source_path, output / "movement" / "source")
    evidence, datasets = collect(
        source,
        teachers,
        control,
        output / "terrain" / "source" / "scenes",
        output / "demonstrations",
    )
    config = {
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "batch_per_term": BATCH_SIZE,
        "saved_steps": SAVES,
        "eligible_paths": [name for name, row in evidence.items() if row["accepted"]],
        "rows": {key: len(values[0]) for key, values in (datasets or {}).items()},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"GO2_TERRAIN_MOTION dataset {config['rows']}", flush=True)
    if datasets is not None:
        torch.save(datasets, output / "labels.pt")
        for arm in ("motion-only", "preserve"):
            for checkpoint, errors in train(source_path, output / arm, datasets, arm == "preserve"):
                label = f"{arm}-{checkpoint.stem}"
                summary[label] = evaluate(checkpoint, output, label) | {"rmse": errors}
                verify_extra(checkpoint, output / "movement" / label)
                print(f"GO2_TERRAIN_MOTION {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
