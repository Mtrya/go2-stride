"""Compare two flat command samplers when continuing a terrain checkpoint."""

import json
import subprocess
import sys
import tomllib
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
    source = fixture / "policy-0600.pt"
    recipe = (fixture / "rough-terrain-scaled-curriculum.toml").read_text()
    prefix, suffix = recipe.split("[environment]\n", 1)
    old_environment, terrain = suffix.split("[terrain]\n", 1)
    balanced_sampler = tomllib.loads(old_environment)
    flat = tomllib.loads((fixture / "flat-ground-scaled-all-axes.toml").read_text())["environment"]
    for key in (
        "command_ranges",
        "command_min_abs_vx_m_s",
        "command_min_abs_vy_m_s",
        "command_mode_weights",
    ):
        balanced_sampler[key] = flat[key]
    balanced_sampler["command_anchor_fraction"] = 0.0
    balanced_environment = "".join(
        f"{key} = {json.dumps(value)}\n" for key, value in balanced_sampler.items()
    )
    results = {"source": evaluate(source, output, "source")}
    for arm, environment in (("control", old_environment), ("balanced", balanced_environment)):
        config = output / f"{arm}.toml"
        config.write_text(
            "[training]\ncheckpoint_every = 20\n\n"
            + prefix
            + "[environment]\n"
            + environment
            + "\n[terrain]\nflat_envs_per_group = 3\n"
            + terrain
            + "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
            + "actor_learning_rate_multiplier = 0.25\n"
        )
        training = output / arm
        print(f"GO2_TERRAIN_FLAT_COMMANDS {arm} started", flush=True)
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
            print(f"GO2_TERRAIN_FLAT_COMMANDS {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
