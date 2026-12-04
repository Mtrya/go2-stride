"""Compare zero-command yaw tracking scales with a matched continuation."""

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
    source = fixture / "policy-0060.pt"
    recipe = (fixture / "stance.toml").read_text()
    replay = output / "replay"
    replay.mkdir()
    results = {"source": score(source, replay / "source", "all", video=False)}
    for arm in ("control", "stop-yaw-025"):
        path = output / f"{arm}.toml"
        arm_recipe = recipe
        if arm == "stop-yaw-025":
            arm_recipe = recipe.replace(
                "[environment]\n", "[environment]\nstop_yaw_error_scale = 0.025\n"
            )
        path.write_text(arm_recipe)
        training = output / arm
        print(f"GO2_STOP_YAW training {arm}", flush=True)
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
                str(source),
                "--config",
                str(path),
                "--output",
                str(training),
            ],
            check=True,
        )
        for weight in sorted(training.glob("policy-*.pt")):
            name = f"{arm}-{weight.stem}"
            results[name] = score(weight, replay / name, "all", video=False)
            print(f"GO2_STOP_YAW {name} all_routes={results[name]}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
