"""Isolate stop action targets after qualified reverse motion."""

import json
import sys
from pathlib import Path

import torch

from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    evaluate_policy_in_mujoco,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from backward_fit import cases, loss, verify_extra  # noqa: E402
from evaluate import evaluate  # noqa: E402
from reverse_stop import Replay  # noqa: E402
from run_scaled_flat_ppo import score_segments  # noqa: E402

SAVES = (100, 250, 500)
CAPTURE = {"backward-lower": "full-0250", "backward-after-forward": "full-0500"}


class ObserveStop(Replay):
    def __init__(self, mover, stopper, stop_tick):
        super().__init__(mover, mover, stopper, stop_tick, stop_tick)
        self.samples = []

    def actor_step(self, obs, state):
        stopped = self.tick >= self.end
        mean, updated = super().actor_step(obs, state)
        if stopped:
            self.samples.append((obs.clone(), mean.tanh()))
        return mean, updated


@torch.no_grad()
def observe_stops(source, control, stopper, students, folder):
    folder.mkdir()
    observations = []
    actions = []
    for route, schedule, target_stage in cases():
        if route not in CAPTURE:
            continue
        stop_tick = sum(step_count(phase.duration_s, control.period_s) for phase in schedule[:-1])
        replay = ObserveStop(students[CAPTURE[route]], stopper, stop_tick)
        feet = []
        summary, rows = evaluate_policy_in_mujoco(replay, control, schedule, foot_samples=feet)
        assert summary.finite and not summary.fell and len(rows) == stop_tick + 50
        assert len(feet) == 4 * len(rows)
        scores = score_segments(rows, feet, schedule, control.period_s, True)
        assert scores[target_stage]["pass"] and scores[-1]["pass"], (route, scores[-2:])
        assert len(replay.samples) == 50
        obs, target = zip(*replay.samples, strict=True)
        observations.extend(obs)
        actions.extend(target)
        (folder / f"{route}.json").write_text(json.dumps(scores, allow_nan=False) + "\n")
        save_trajectory_csv(folder / f"{route}.csv", rows)
        save_foot_trajectory_csv(folder / f"{route}-feet.csv", feet)
    obs = torch.stack(observations).clone()
    preferred = torch.stack(actions).clone()
    assert len(obs) == 100 and (obs[:, :3] == 0).all()
    original, _ = source.actor_step(obs, None)
    assert torch.isfinite(obs).all() and torch.isfinite(preferred).all()
    assert torch.isfinite(original).all()
    return {"source-stop": (obs, original.tanh()), "teacher-stop": (obs, preferred)}


def sample(data, count, generator):
    return torch.randint(len(data[0]), (count,), generator=generator)


def fit(source_path, folder, existing, stop_data):
    actor, control = load_policy(source_path)
    optimizer = torch.optim.Adam(actor.actor.parameters(), lr=5e-5)
    random = {name: torch.Generator().manual_seed(seed) for seed, name in enumerate(existing, 1)}
    stop_random = torch.Generator().manual_seed(5)
    terms = (
        ("backward", 128, 1.0),
        ("preserve", 128, 0.5),
        ("obstacles", 32, 0.25),
        ("stops", 32, 0.25),
    )
    folder.mkdir()
    for step in range(1, SAVES[-1] + 1):
        objective = 0.5 * loss(actor, stop_data, sample(stop_data, 64, stop_random))
        for name, size, weight in terms:
            data = existing[name]
            indices = sample(data, size, random[name])
            if name == "preserve":
                indices = indices[:64]
            objective += weight * loss(actor, data, indices)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step in SAVES:
            checkpoint = folder / f"policy-{step:04d}.pt"
            save_policy(checkpoint, actor, control)
            yield checkpoint


def main(fixture, output):
    torch.set_num_threads(4)
    source_path = fixture / "source.pt"
    source, control = load_policy(source_path)
    assert control.period_s == 0.02
    assert source.config.actor_history == "none" and not source.config.forward_height_probes_m
    actors = {}
    for label in ("full-0250", "full-0500", "flat-35"):
        actor, other_control = load_policy(fixture / f"{label}.pt")
        assert other_control == control
        assert actor.config.actor_obs_size == source.config.actor_obs_size
        assert actor.config.actor_history == "none" and not actor.config.forward_height_probes_m
        actors[label] = actor
    static = torch.load(fixture / "labels.pt", weights_only=True, map_location="cpu")
    relabeled = torch.load(
        fixture / "student-state-labels.pt", weights_only=True, map_location="cpu"
    )
    existing = static | relabeled
    assert tuple(existing) == ("backward", "preserve", "obstacles", "stops")
    assert [len(pair[0]) for pair in existing.values()] == [900, 7900, 2124, 1400]
    (output / "flat").mkdir(parents=True)
    (output / "terrain").mkdir()
    stop_data = observe_stops(source, control, actors["flat-35"], actors, output / "demonstrations")
    torch.save(stop_data, output / "reverse-stop-labels.pt")
    with torch.no_grad():
        difference = (
            (stop_data["source-stop"][1] - stop_data["teacher-stop"][1])
            .square()
            .mean()
            .sqrt()
            .item()
        )
    config = {
        "reverse_stop_rows": 100,
        "stop_target_rmse": difference,
        "seed": 1,
        "saved_steps": SAVES,
    }
    (output / "config.json").write_text(json.dumps(config, allow_nan=False) + "\n")
    print(f"GO2_TERRAIN_STOP_DISTILL recovered {config}", flush=True)
    results = {"source": evaluate(source_path, output, "source")}
    verify_extra(source_path, output / "movement" / "source")
    for arm, data in stop_data.items():
        for checkpoint in fit(source_path, output / arm, existing, data):
            label = f"{arm}-{checkpoint.stem}"
            results[label] = evaluate(checkpoint, output, label)
            verify_extra(checkpoint, output / "movement" / label)
            print(f"GO2_TERRAIN_STOP_DISTILL {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
