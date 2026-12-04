"""Continue a switching policy with and without a supporting-foot slip penalty."""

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
    recipe = (fixture / "switching.toml").read_text()
    recipe = (
        recipe.replace("checkpoint_every = 50", "checkpoint_every = 30")
        + "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
    )
    source = fixture / "policy-0200.pt"
    evaluations = output / "replay"
    evaluations.mkdir()
    results = {"source": score(source, evaluations / "source", "four", video=False)}
    for arm, strength in (("slip-0", 0.0), ("slip-05", 0.5)):
        path = output / f"{arm}.toml"
        path.write_text(
            recipe.replace("[environment]\n", f"[environment]\nfoot_slip = {strength}\n")
        )
        run = output / arm
        print(f"GO2_FOOT_SLIP {arm} training started", flush=True)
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
                "--config",
                str(path),
                "--init-policy",
                str(source),
                "--output",
                str(run),
            ],
            check=True,
        )
        for checkpoint in sorted(run.glob("policy-*.pt")):
            name = f"{arm}-{checkpoint.stem}"
            results[name] = score(checkpoint, evaluations / name, "four", video=False)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
