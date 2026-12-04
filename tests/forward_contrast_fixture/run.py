"""Train the matching forward-height policies and replay their sensing ablations."""

import json
import sys
from pathlib import Path

import torch
from actions import probe
from analyze import paired_signal
from replay import replay

from go2_stride.genesis.train import main as train
from go2_stride.mujoco.terrain import generate_terrain
from go2_stride.rl.policy import load_policy

CASES = ("obstacles-0", "obstacles-longer")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(fixture, output):
    torch.set_num_threads(4)
    output.mkdir()
    (output / "scenes").mkdir()
    for file in (fixture / "scenes").glob("*.json"):
        (output / "scenes" / file.name).write_bytes(file.read_bytes())
    for case in ("flat", *CASES):
        path = output / "scenes" / f"{case}.json"
        settings = json.loads(path.read_text()) if path.exists() else {"terrain": "flat"}
        generate_terrain(
            output / "generated" / case,
            settings["terrain"],
            seed=settings.get("seed"),
            parameter_overrides=settings.get("parameters"),
        )

    source = fixture / "window-source.pt"
    recipe = (fixture / "height.toml").read_text()
    result = {}
    for scale in (1, 4):
        label = f"contrast-{scale}"
        config = output / f"{label}.toml"
        config.write_text(
            recipe.replace("[policy]\n", f"[policy]\nforward_height_contrast_scale = {scale}.0\n")
        )
        run = output / label
        print(f"GO2_FORWARD_CONTRAST {label} training", flush=True)
        assert (
            train(
                [
                    "--device",
                    "cpu",
                    "--seed",
                    "1",
                    "--num-envs",
                    "32",
                    "--rollout-steps",
                    "24",
                    "--iterations",
                    "50",
                    "--config",
                    str(config),
                    "--actor-history",
                    "window",
                    "--history-size",
                    "6",
                    "--init-policy",
                    str(source),
                    "--init-forward-height",
                    "--output",
                    str(run),
                ]
            )
            == 0
        )
        checkpoint = run / "policy-0050.pt"
        policy, _ = load_policy(checkpoint)
        assert policy.config.forward_height_contrast_scale == scale
        full = output / "replays" / label
        masked = output / "replays" / f"{label}-masked"
        result[label] = {}
        for case in ("flat", *CASES):
            replay(output, case, checkpoint, full)
            if case == "flat":
                continue
            replay(output, case, checkpoint, masked, mask=True)
            a, b = (json.loads((path / f"{case}.json").read_text()) for path in (full, masked))
            cutoff = min(
                metrics["first_obstacle_contact"]["sim_time_s"]
                if metrics["first_obstacle_contact"]
                else metrics["survival_time_s"]
                for metrics in (a, b)
            )
            flat = json.loads((full / "flat.json").read_text())
            result[label][case] = {
                "full": a,
                "masked": b,
                "paired_cutoff_s": cutoff,
                "full_vs_masked": paired_signal(full, case, masked, case, cutoff),
                "full_vs_flat": paired_signal(
                    full, case, full, "flat", min(cutoff, flat["survival_time_s"])
                ),
                "same_state": probe(output, checkpoint, case, cutoff),
            }
    write_json(output / "summary.json", result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
