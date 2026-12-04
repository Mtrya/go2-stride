"""Compare zero-command planar tracking scales on a fixed terrain start."""

import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
from eval_terrain_candidate import main as evaluate_terrain  # noqa: E402
from run_scaled_flat_ppo import score  # noqa: E402


def evaluate(checkpoint, output, label):
    flat = output / "flat" / label
    score(checkpoint, flat, "all", video=False)
    flat_routes = json.loads((flat / "summary.json").read_text())
    terrain = output / "terrain" / label
    command = [str(checkpoint), str(terrain)]
    if label != "source":
        command += ["--scenes-dir", str(output / "terrain" / "source" / "scenes")]
    if evaluate_terrain(command) != 0:
        raise RuntimeError(f"Development terrain evaluation failed for {label}")
    terrain_report = json.loads((terrain / "summary.json").read_text())
    return {
        "passed_flat_routes": [name for name, route in flat_routes.items() if route["pass"]],
        "passed_terrain_scenes": [
            name for name, scene in terrain_report["scenes"].items() if scene["pass"]
        ],
    }


def main(fixture, output):
    torch.set_num_threads(4)
    (output / "flat").mkdir(parents=True)
    (output / "terrain").mkdir()
    source = fixture / "terrain-50.pt"
    recipe = (fixture / "balanced.toml").read_text(encoding="utf-8")
    results = {"source": evaluate(source, output, "source")}
    for arm, scale in (("control", 0.25), ("stop-scale", 0.025)):
        config = output / f"{arm}.toml"
        config.write_text(
            recipe.replace(
                "[environment]\n", f"[environment]\nstop_linear_error_scale = {scale}\n"
            ),
            encoding="utf-8",
        )
        training = output / arm
        print(f"GO2_TERRAIN_STOP_LINEAR_SCALE {arm} started", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "go2_stride.genesis.train",
                "--device",
                "cpu",
                "--num-envs",
                "48",
                "--rollout-steps",
                "24",
                "--iterations",
                "60",
                "--seed",
                "1",
                "--init-policy",
                str(source),
                "--config",
                str(config),
                "--output",
                str(training),
            ],
            check=True,
        )
        for checkpoint in sorted(training.glob("policy-*.pt")):
            label = f"{arm}-{checkpoint.stem}"
            results[label] = evaluate(checkpoint, output, label)
            print(f"GO2_TERRAIN_STOP_LINEAR_SCALE {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
