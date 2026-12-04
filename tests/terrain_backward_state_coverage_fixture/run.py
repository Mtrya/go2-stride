"""Measure retention after labeling original actions on student observations."""

import json
import sys
from pathlib import Path

import torch

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import CommandSegment, evaluate_policy_in_mujoco
from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from backward_fit import loss, verify_extra  # noqa: E402
from evaluate import evaluate  # noqa: E402
from run_scaled_flat_ppo import MOTIONS, STOP  # noqa: E402

SEED = 1
SAVES = (100, 250, 500)
STUDENTS = ("full-0250", "full-0500")
OBSTACLES = ("obstacles-30mm", "obstacles-55mm")


class RecordObservations(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.config = policy.config
        self.observations = []

    def initial_actor_state(self):
        return self.policy.initial_actor_state()

    def actor_step(self, obs, state):
        self.observations.append(obs.clone())
        return self.policy.actor_step(obs, state)


def observe(student, control, schedule, scene=None):
    recorder = RecordObservations(student)
    rollout, samples = evaluate_policy_in_mujoco(recorder, control, schedule, scene_path=scene)
    assert rollout.finite and len(samples) == rollout.completed_steps == len(recorder.observations)
    return torch.stack(recorder.observations), rollout


@torch.no_grad()
def collect(source, students, control, scenes):
    observed = {"obstacles": [], "stops": []}
    counts = {}
    for label, student in students.items():
        counts[label] = {}
        for name in OBSTACLES:
            path = scenes / name
            spec = json.loads((path / "regular.json").read_text())
            schedule = tuple(CommandSegment(**phase) for phase in spec)
            obs, rollout = observe(student, control, schedule, path / "scene.xml")
            counts[label][name] = {"frames": len(obs), "fell": rollout.fell}
            observed["obstacles"].append(obs)
        stop_steps = step_count(STOP.duration_s, control.period_s)
        for name, motion in MOTIONS.items():
            if name == "backward":
                continue
            obs, rollout = observe(student, control, (STOP, motion, STOP))
            is_zero = (obs[:, :3] == 0).all(dim=1)
            selected = obs[is_zero].clone()
            assert stop_steps <= len(selected) <= 2 * stop_steps
            counts[label][name] = {"frames": len(selected), "fell": rollout.fell}
            observed["stops"].append(selected)
    data = {}
    for name, routes in observed.items():
        inputs = torch.cat(routes)
        target, _ = source.actor_step(inputs, None)
        assert torch.isfinite(inputs).all() and torch.isfinite(target).all()
        data[name] = inputs, target.tanh()
    return data, counts


def draw(dataset, size, random):
    return torch.randint(len(dataset[0]), (size,), generator=random)


def fit(source_path, datasets, folder, use_student_states):
    actor, control = load_policy(source_path)
    optimizer = torch.optim.Adam(actor.actor.parameters(), lr=5e-5)
    random = {
        key: torch.Generator().manual_seed(SEED + offset) for offset, key in enumerate(datasets)
    }
    folder.mkdir()
    for step in range(1, SAVES[-1] + 1):
        reverse = datasets["backward"]
        preserve = datasets["preserve"]
        reverse_indices = draw(reverse, 128, random["backward"])
        preserve_indices = draw(preserve, 128, random["preserve"])
        objective = loss(actor, reverse, reverse_indices)
        if use_student_states:
            objective += 0.5 * loss(actor, preserve, preserve_indices[:64])
            for key in ("obstacles", "stops"):
                objective += 0.25 * loss(actor, datasets[key], draw(datasets[key], 32, random[key]))
        else:
            objective += loss(actor, preserve, preserve_indices)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step in SAVES:
            with torch.no_grad():
                rmse = {key: loss(actor, data).sqrt().item() for key, data in datasets.items()}
            checkpoint = folder / f"policy-{step:04d}.pt"
            save_policy(checkpoint, actor, control)
            yield checkpoint, rmse


def main(fixture, output):
    torch.set_num_threads(4)
    (output / "flat").mkdir(parents=True)
    (output / "terrain").mkdir()
    source_path = fixture / "source.pt"
    source, control = load_policy(source_path)
    assert source.config.actor_history == "none" and not source.config.forward_height_probes_m
    students = {}
    for name in STUDENTS:
        model, model_control = load_policy(fixture / f"{name}.pt")
        assert model_control == control and model.config == source.config
        students[name] = model
    original = torch.load(fixture / "labels.pt", weights_only=True, map_location="cpu")
    assert tuple(original) == ("backward", "preserve")
    assert [len(value[0]) for value in original.values()] == [900, 7900]
    for obs, targets in original.values():
        assert obs.shape == (len(obs), source.config.actor_obs_size)
        assert targets.shape == (len(obs), source.config.action_size)
        assert torch.isfinite(obs).all() and torch.isfinite(targets).all()

    summary = {"source": evaluate(source_path, output, "source")}
    verify_extra(source_path, output / "movement" / "source")
    scenes = output / "terrain" / "source" / "scenes"
    relabeled, counts = collect(source, students, control, scenes)
    datasets = original | relabeled
    metadata = {
        "seed": SEED,
        "rows": {key: len(pair[0]) for key, pair in datasets.items()},
        "student_routes": counts,
        "saved_steps": SAVES,
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    torch.save(relabeled, output / "student-state-labels.pt")
    print(f"GO2_TERRAIN_STATE_COVERAGE dataset {metadata['rows']}", flush=True)
    for arm in ("static", "student-state"):
        for checkpoint, rmse in fit(source_path, datasets, output / arm, arm == "student-state"):
            label = f"{arm}-{checkpoint.stem}"
            summary[label] = evaluate(checkpoint, output, label) | {"rmse": rmse}
            verify_extra(checkpoint, output / "movement" / label)
            print(f"GO2_TERRAIN_STATE_COVERAGE {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
