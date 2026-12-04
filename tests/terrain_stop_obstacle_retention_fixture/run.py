"""Compare uniform and obstacle-focused motion preservation while fitting stop labels."""

import json
import sys
from math import ceil
from pathlib import Path

import torch

from go2_stride.mujoco.eval import CommandSegment, evaluate_policy_in_mujoco
from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from evaluate import evaluate  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP  # noqa: E402

SEED = 1
STEPS = 500
SAVES = (100, 250, 500)
LEARNING_RATE = 5e-5
BATCH_SIZE = 128
DEVELOPMENT_SCENES = ("flat", "ramp-8deg", "stairs-45mm", "obstacles-30mm", "obstacles-55mm")
FOCUSED_SCENES = ("obstacles-30mm", "obstacles-55mm")
HELD_STOP_LABELS = {"turn-left", "turn-right"}


class LabelCollector(torch.nn.Module):
    def __init__(self, source, teacher=None):
        super().__init__()
        self.source = source
        self.teacher = teacher
        self.config = source.config
        self.has_moved = False
        self.stop_rows = []
        self.preserve_rows = []

    def initial_actor_state(self):
        return self.source.initial_actor_state()

    def actor_step(self, obs, state):
        stationary = not bool(obs[:3].any())
        self.has_moved |= not stationary
        give_stop_label = self.has_moved and stationary
        policy = self.teacher if give_stop_label and self.teacher is not None else self.source
        mean, next_state = policy.actor_step(obs, state)
        row = obs.clone(), mean.tanh()
        if give_stop_label:
            if self.teacher is not None:
                self.stop_rows.append(row)
        else:
            self.preserve_rows.append(row)
        return mean, next_state


def collect(source, teacher, control, terrain):
    scenes = terrain / "scenes"
    stops, held, preserve = [], [], []
    focused = {}
    for route, motion in MOTIONS.items():
        collector = LabelCollector(source, teacher)
        result, _ = evaluate_policy_in_mujoco(collector, control, (STOP, motion, STOP))
        assert not result.fell and len(collector.stop_rows) == 50
        (held if route in HELD_STOP_LABELS else stops).extend(collector.stop_rows)
        if route not in HELD_STOP_LABELS:
            preserve.extend(collector.preserve_rows)
    for name in DEVELOPMENT_SCENES:
        scene = scenes / name
        schedule = tuple(
            CommandSegment(**item) for item in json.loads((scene / "regular.json").read_text())
        )
        collector = LabelCollector(source)
        result, _ = evaluate_policy_in_mujoco(
            collector, control, schedule, scene_path=scene / "scene.xml"
        )
        assert result.finite and not result.fell and collector.preserve_rows
        preserve.extend(collector.preserve_rows)
        if name in FOCUSED_SCENES:
            metrics = json.loads((terrain / f"{name}.json").read_text())
            first = metrics["first_obstacle_contact"]["sim_time_s"]
            last = metrics["obstacle_clearance"]["first_all_feet_clear_s"]
            start_step = ceil(first / control.period_s - 1e-8) - 1
            end_step = ceil(last / control.period_s - 1e-8)
            assert 0 <= start_step < end_step <= len(collector.preserve_rows)
            focused[name] = pack(collector.preserve_rows[start_step:end_step])
    datasets = {
        key: pack(rows) for key, rows in (("stop", stops), ("held", held), ("preserve", preserve))
    }
    datasets.update(focused)
    return datasets


def pack(rows):
    inputs, targets = zip(*rows, strict=True)
    return torch.stack(inputs).clone(), torch.stack(targets).clone()


def loss(policy, dataset, indices=None):
    obs, target = dataset
    if indices is not None:
        obs, target = obs[indices], target[indices]
    mean, _ = policy.actor_step(obs, None)
    return (mean.tanh() - target).square().mean()


def train(fixture, output, datasets, label):
    student, control = load_policy(fixture / "terrain-50.pt")
    directory = output / label
    directory.mkdir()
    optimiser = torch.optim.Adam(student.actor.parameters(), lr=LEARNING_RATE)
    random = torch.Generator().manual_seed(SEED)
    preservation_random = torch.Generator().manual_seed(SEED + 1)
    focus_random = torch.Generator().manual_seed(SEED + 2)
    checkpoints = []
    with (directory / "training.jsonl").open("w", encoding="utf-8") as logs:
        for step in range(1, STEPS + 1):
            indices = torch.randint(len(datasets["stop"][0]), (BATCH_SIZE,), generator=random)
            objective = loss(student, datasets["stop"], indices)
            preserve = datasets["preserve"]
            preserve_indices = torch.randint(
                len(preserve[0]), (BATCH_SIZE,), generator=preservation_random
            )
            if label == "obstacle-focus":
                background = loss(student, preserve, preserve_indices[:64])
                obstacle_losses = []
                for scene in FOCUSED_SCENES:
                    dataset = datasets[scene]
                    focus_indices = torch.randint(len(dataset[0]), (32,), generator=focus_random)
                    obstacle_losses.append(loss(student, dataset, focus_indices))
                objective = objective + 0.5 * background + 0.25 * sum(obstacle_losses)
            else:
                objective = objective + loss(student, preserve, preserve_indices)
            optimiser.zero_grad(set_to_none=True)
            objective.backward()
            optimiser.step()
            if step == 1 or step % 25 == 0:
                with torch.no_grad():
                    report = {
                        key: loss(student, dataset).sqrt().item()
                        for key, dataset in datasets.items()
                    }
                logs.write(json.dumps({"step": step, "rmse": report}, allow_nan=False) + "\n")
            if step in SAVES:
                checkpoint = directory / f"policy-{step:04d}.pt"
                save_policy(checkpoint, student, control)
                checkpoints.append(checkpoint)
    return checkpoints


def main(fixture, output):
    torch.set_num_threads(4)
    (output / "flat").mkdir(parents=True)
    (output / "terrain").mkdir()
    source, control = load_policy(fixture / "terrain-50.pt")
    teacher, teacher_control = load_policy(fixture / "flat-35.pt")
    assert (
        teacher_control == control and source.config.actor_obs_size == teacher.config.actor_obs_size
    )
    for policy in (source, teacher):
        assert policy.config.actor_history == "none" and not policy.config.forward_height_probes_m
    results = {"source": evaluate(fixture / "terrain-50.pt", output, "source")}
    datasets = collect(source, teacher, control, output / "terrain" / "source")
    torch.save(datasets, output / "labels.pt")
    config = {
        "seed": SEED,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "batch_per_term": BATCH_SIZE,
        "saved_steps": list(SAVES),
        "rows": {key: len(dataset[0]) for key, dataset in datasets.items()},
        "preservation_batch": {"uniform": [128, 0, 0], "obstacle-focus": [64, 32, 32]},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    assert config["rows"]["stop"] == 300 and config["rows"]["held"] == 100
    print(f"GO2_TERRAIN_STOP_OBSTACLE dataset {config['rows']}", flush=True)
    for label in ("uniform", "obstacle-focus"):
        for checkpoint in train(fixture, output, datasets, label):
            name = f"{label}-{checkpoint.stem}"
            results[name] = evaluate(checkpoint, output, name)
            print(f"GO2_TERRAIN_STOP_OBSTACLE {name} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
