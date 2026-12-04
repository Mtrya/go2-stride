"""Compare three-axis and four-axis PPO from the same verified walking policy."""

import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import score  # noqa: E402


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    reference = fixture / "policy-0030.pt"
    recipe = (fixture / "stop-025.toml").read_text()
    recipe = recipe.replace("checkpoint_every = 10", "checkpoint_every = 20")
    evaluation = output / "replay"
    evaluation.mkdir()
    if not score(reference, output / "four-reference", "four", video=False):
        raise RuntimeError("The source policy did not reproduce all six four-axis routes")
    results = {"source": score(reference, evaluation / "source", "all", video=False)}

    for arm in ("four", "three-axis"):
        arm_recipe = recipe
        if arm == "three-axis":
            arm_recipe = recipe.replace("[0.0, 0.0]]", "[-0.60, 0.60]]").replace(
                "[23, 23, 0, 4, 0]", "[18, 18, 6, 4, 4]"
            )
        path = output / f"{arm}.toml"
        path.write_text(arm_recipe)
        training = output / arm
        print(f"GO2_THREE_AXIS_RESUME started {arm}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "go2_stride.genesis.train",
                "--device",
                "cpu",
                "--num-envs",
                "64",
                "--iterations",
                "60",
                "--init-policy",
                str(reference),
                "--config",
                str(path),
                "--output",
                str(training),
            ],
            check=True,
        )
        for checkpoint in sorted(training.glob("policy-*.pt")):
            name = f"{arm}-{checkpoint.stem}"
            results[name] = score(checkpoint, evaluation / name, "all", video=False)
            print(f"GO2_THREE_AXIS_RESUME {name} all_routes={results[name]}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
