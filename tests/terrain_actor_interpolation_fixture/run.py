"""Screen fixed actor checkpoints between three points on one training lineage."""

import json
import sys
from pathlib import Path

import torch

from go2_stride.rl.policy import load_policy, save_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from eval_terrain_candidate import main as evaluate_terrain  # noqa: E402
from run_scaled_flat_ppo import score  # noqa: E402


def evaluate(path, output, label):
    flat = output / "flat" / label
    score(path, flat, "all", video=False)
    terrain = output / "terrain" / label
    args = [str(path), str(terrain)]
    if label != "source":
        args += ["--scenes-dir", str(output / "terrain" / "source" / "scenes")]
    if evaluate_terrain(args) != 0:
        raise RuntimeError(f"Development terrain replay failed for {label}")
    return {
        "flat": json.loads((flat / "summary.json").read_text()),
        "terrain": json.loads((terrain / "summary.json").read_text())["scenes"],
    }


def main(fixture, output):
    torch.set_num_threads(4)
    for folder in ("flat", "terrain", "weights"):
        (output / folder).mkdir(parents=True)
    latest_path = fixture / "balanced-0060.pt"
    latest, control = load_policy(latest_path)
    assert latest.config.actor_history == "none" and not latest.config.normalize_observations
    reference = latest.actor.state_dict()
    results = {"source": evaluate(latest_path, output, "source")}
    for label, fractions in (("terrain", (25, 50, 75)), ("flat", (15, 35, 60, 80))):
        earlier_path = fixture / f"{label}.pt"
        earlier, earlier_control = load_policy(earlier_path)
        earlier_state = earlier.actor.state_dict()
        assert earlier_control == control
        assert earlier.config.actor_history == "none" and not earlier.config.normalize_observations
        assert tuple(earlier_state) == tuple(reference)
        assert all(earlier_state[k].shape == reference[k].shape for k in reference)
        results[label] = evaluate(earlier_path, output, label)
        for fraction in fractions:
            name = f"{label}-{fraction:02d}"
            blended, _ = load_policy(latest_path)
            blended.actor.load_state_dict(
                {k: torch.lerp(reference[k], earlier_state[k], fraction / 100) for k in reference}
            )
            weight = output / "weights" / f"{name}.pt"
            save_policy(weight, blended, control)
            results[name] = evaluate(weight, output, name)
            print(f"GO2_TERRAIN_ACTOR_INTERPOLATION {name} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
