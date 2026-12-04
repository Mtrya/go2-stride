"""Compare a lateral stance penalty with a matched continuation."""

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
    source = fixture / "policy-0300.pt"
    recipe = (
        (fixture / "three-axis.toml")
        .read_text()
        .replace("checkpoint_every = 100", "checkpoint_every = 20")
    )
    recipe += "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
    evaluations = output / "replay"
    evaluations.mkdir()
    results = {"source": score(source, evaluations / "source", "all", video=False)}
    for arm, coefficient in (("control", 0.0), ("stance", 0.3)):
        path = output / f"{arm}.toml"
        path.write_text(
            recipe.replace(
                "[environment]\n", f"[environment]\nlateral_stance_penalty = {coefficient}\n"
            )
        )
        training = output / arm
        print(f"GO2_LATERAL_STANCE training {arm}", flush=True)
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
            results[name] = score(weight, evaluations / name, "all", video=False)
            print(f"GO2_LATERAL_STANCE {name} all_routes={results[name]}", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
