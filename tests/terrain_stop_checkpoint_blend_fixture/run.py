"""Evaluate fixed Actor blends between two checkpoints of one training run."""

import json
import sys
from pathlib import Path

import torch
from evaluate import evaluate

from go2_stride.rl.policy import load_policy, save_policy


def main(fixture, output):
    torch.set_num_threads(4)
    for folder in ("flat", "terrain", "weights"):
        (output / folder).mkdir(parents=True)
    early_path = fixture / "uniform-0250.pt"
    late_path = fixture / "uniform-0500.pt"
    early, control = load_policy(early_path)
    late, late_control = load_policy(late_path)
    assert early.config == late.config and control == late_control
    assert early.config.actor_history == "none" and not early.config.normalize_observations
    early_state, late_state = early.actor.state_dict(), late.actor.state_dict()
    assert early_state.keys() == late_state.keys()
    summary = {"source": evaluate(early_path, output, "source")}
    summary["late"] = evaluate(late_path, output, "late")
    print("GO2_TERRAIN_STOP_BLEND endpoints evaluated", flush=True)
    for index in (25, 50, 75):
        candidate, _ = load_policy(early_path)
        candidate.actor.load_state_dict(
            {key: torch.lerp(early_state[key], late_state[key], index / 100) for key in early_state}
        )
        label = f"blend-{index:02d}"
        checkpoint = output / "weights" / f"{label}.pt"
        save_policy(checkpoint, candidate, control)
        summary[label] = evaluate(checkpoint, output, label)
        print(f"GO2_TERRAIN_STOP_BLEND {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
