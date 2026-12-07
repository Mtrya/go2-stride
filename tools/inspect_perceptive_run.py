"""Verify a completed checkpoint and its training log for the #409 development run."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import file_digest
from math import isclose
from pathlib import Path

from go2_stride.genesis.continuation import build_model_settings, read_settings
from go2_stride.genesis.terrain_commands import ManeuverPhase
from go2_stride.perception import HEIGHT_PROBES_M
from go2_stride.rl.policy import load_policy

RECIPE = Path(__file__).resolve().parents[1] / "configs/rough-terrain-perceptive-development.toml"
PHASES = tuple(phase.name.lower() for phase in ManeuverPhase if phase != ManeuverPhase.INACTIVE)
MANEUVER_TERRAINS = ("ramp", "rough", "rubble")


def inspect_run(directory: Path, update: int) -> dict:
    recipe = read_settings(RECIPE)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    training = recipe["training"]
    if config["training"] != training or "initial_checkpoint" in config:
        raise ValueError("Expected the frozen #409 budget and training from scratch")
    for section in ("environment", "terrain", "ppo"):
        for key, value in recipe[section].items():
            if config[section][key] != value:
                raise ValueError(f"Run settings differ from the recipe at {section}.{key}")
    if not 0 < update <= training["iterations"] or update % training["checkpoint_every"]:
        raise ValueError("Choose a saved update from the frozen #409 recipe")

    steps = training["num_envs"] * training["rollout_steps"]
    ramp_updates = recipe["environment"]["height_scan_noise"]["ramp_updates"]
    totals = {kind: Counter(dict.fromkeys(PHASES, 0)) for kind in config["terrain"]["kind_order"]}
    noise_modes_seen = [False, False, False]
    with (directory / "training.jsonl").open(encoding="utf-8") as stream:
        for i in range(1, update + 1):
            line = stream.readline()
            if not line:
                raise ValueError(f"Training log ends before update {i}")
            row = json.loads(line)
            if row["iteration"] != i or row["transitions"] != i * steps:
                raise ValueError(f"Unexpected iteration or transition count at update {i}")
            noise = row["height_scan_noise"]
            if not isclose(noise["scale"], min((i - 1) / ramp_updates, 1.0)):
                raise ValueError(f"Incorrect height noise ramp at update {i}")
            modes = noise["active_modes"]
            if (
                len(modes) != 3
                or any(type(n) is not int or n < 0 for n in modes)
                or (sum(modes) != training["num_envs"])
            ):
                raise ValueError(f"Incorrect height noise mode counts at update {i}")
            if noise["scale"] > 0:
                noise_modes_seen = [seen or n > 0 for seen, n in zip(noise_modes_seen, modes)]
            coverage = row["terrain"]["maneuver_command_steps"]
            if coverage.keys() != totals.keys():
                raise ValueError(f"Unexpected maneuver terrains at update {i}")
            for kind, counts in coverage.items():
                if counts.keys() != totals[kind].keys() or any(
                    type(n) is not int or n < 0 or (n and kind not in MANEUVER_TERRAINS)
                    for n in counts.values()
                ):
                    raise ValueError(f"Incorrect {kind} maneuver counts at update {i}")
                totals[kind].update(counts)
            if sum(n for counts in coverage.values() for n in counts.values()) > steps:
                raise ValueError(f"Maneuver counts exceed the rollout at update {i}")

    checkpoint = directory / f"policy-{update:04d}.pt"
    expected = build_model_settings(recipe, terrain_probe_count=len(HEIGHT_PROBES_M))
    policy, control = load_policy(checkpoint)
    for name, actual, target in (
        ("policy", policy.config, expected.policy_config),
        ("control", control, expected.control),
    ):
        expected_json = json.loads(json.dumps(asdict(target)))
        if actual != target or config[name] != expected_json:
            raise ValueError(f"Checkpoint or run {name} settings differ from the recipe")
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "device": config["device"],
        "genesis_version": config["genesis_version"],
        "torch_version": config["torch_version"],
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "verified_updates": update,
        "verified_transitions": update * steps,
        "noise_modes_seen_after_ramp_start": noise_modes_seen,
        "maneuver_command_steps": {kind: totals[kind] for kind in MANEUVER_TERRAINS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("update", type=int, help="Checkpoint update to verify")
    args = parser.parse_args()
    try:
        result = inspect_run(args.run, args.update)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
