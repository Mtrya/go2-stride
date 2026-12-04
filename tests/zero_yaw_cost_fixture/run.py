"""Compare a stop-only yaw cost with the same small-step continuation."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import torch
import transfer_replay

from go2_stride.rl.policy import load_policy

sys.path.insert(0, str(Path.cwd() / "tools"))
from run_scaled_flat_ppo import score  # noqa: E402


def evaluate(checkpoint, output, label):
    policy, control = load_policy(checkpoint)
    assert policy.config.actor_history == "none" and control.period_s == 0.02
    all_routes = score(checkpoint, output / "mujoco" / label, "all", video=False)
    with torch.inference_mode():
        cases, _ = transfer_replay.genesis_replay(policy, control)
    genesis = {}
    for name, rows in cases.items():
        summary = {"steps": len(rows), "failure": rows[-1]["failure"]}
        for phase, window in (("initial", slice(25, 50)), ("late", slice(375, 400))):
            yaw = [abs(row["velocity"][2]) for row in rows[window]]
            summary[phase] = {
                "samples": len(yaw),
                "absolute_yaw_median_rad_s": median(yaw) if yaw else None,
            }
        genesis[name] = summary
        transfer_replay.write_json(output / "genesis" / f"{label}-{name}.json", rows)
    return {"all_mujoco_routes": all_routes, "genesis": genesis}


def main(fixture, output):
    torch.set_num_threads(4)
    transfer_replay.COMMANDS = ((0, 0, 0), (0.50, 0, 0), (0, 0.25, 0))
    transfer_replay.CASES = ("zero", "forward", "left", "nominal")
    (output / "mujoco").mkdir(parents=True)
    (output / "genesis").mkdir()
    source = fixture / "policy-0020.pt"
    results = {"source": evaluate(source, output, "source")}
    recipe = (fixture / "quarter-actor.toml").read_text()
    for name, weight in (("control", 0.0), ("yaw-cost", 2.0)):
        config = output / f"{name}.toml"
        config.write_text(
            recipe.replace("[environment]\n", f"[environment]\nstop_yaw_rate_cost = {weight}\n")
        )
        run = output / name
        print(f"GO2_ZERO_YAW_COST {name} started", flush=True)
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
                str(config),
                "--output",
                str(run),
            ],
            check=True,
        )
        for checkpoint in sorted(run.glob("policy-*.pt")):
            label = f"{name}-{checkpoint.stem}"
            results[label] = evaluate(checkpoint, output, label)
            print(f"GO2_ZERO_YAW_COST {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
