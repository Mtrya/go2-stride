"""Verify the flat prerequisite and launch the three-axis CPU pilot from scratch."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import RECIPES, score, train  # noqa: E402


def main(reference, output):
    torch.set_num_threads(4)
    output.mkdir()
    source_ok = score(reference, output / "four-reference", "four", video=False)
    if not source_ok:
        raise RuntimeError("The four-axis prerequisite no longer passes all six routes")
    print("GO2_THREE_AXIS four-reference=6/6", flush=True)

    recipe = RECIPES["all"].read_text().replace("checkpoint_every = 50", "checkpoint_every = 100")
    recipe = recipe.replace(
        "[environment]\n", "[environment]\nfoot_slip = 0.5\nstop_linear_error_scale = 0.025\n"
    )
    path = output / "flat-ground-scaled-three-axis-pilot.toml"
    path.write_text(recipe)
    training = output / "training"
    print("GO2_THREE_AXIS training started (CPU, random initialization)", flush=True)
    train("cpu", path, training, num_envs=128)
    evaluations = output / "replay"
    evaluations.mkdir()
    results = {}
    for checkpoint in sorted(training.glob("policy-*.pt")):
        results[checkpoint.stem] = score(
            checkpoint, evaluations / checkpoint.stem, "all", video=False
        )
        print(
            f"GO2_THREE_AXIS {checkpoint.stem} all_routes={results[checkpoint.stem]}",
            flush=True,
        )
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
