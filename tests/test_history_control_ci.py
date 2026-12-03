"""One-off CPU train and sim2sim experiment for the proprioceptive comparison."""

import base64
import csv
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("history_control_fixture")
CASES = ("stairs-0", "stairs-1", "obstacles-0", "obstacles-1")
SAVES = (25, 50, 75, 100)


def _rollout(checkpoint, case, terrain_dir, folder):
    folder.mkdir(parents=True, exist_ok=True)
    metrics = folder / f"{case}.json"
    speeds = folder / f"{case}-velocity.csv"
    feet = folder / f"{case}-feet.csv"
    assert (
        evaluate(
            [
                str(checkpoint),
                "--terrain-dir",
                str(terrain_dir),
                "--schedule",
                str(FIXTURE / "cross.json"),
                "--track-obstacle-contact",
                "--metrics-out",
                str(metrics),
                "--trajectory-out",
                str(speeds),
                "--foot-trajectory-out",
                str(feet),
            ]
        )
        == 0
    )
    return metrics, speeds, feet


def _evaluate(checkpoint, terrain_root, folder):
    _, flat_speed, flat_feet = _rollout(checkpoint, "flat", terrain_root / "flat", folder)
    outcomes = {}
    for case in CASES:
        metrics, velocity, feet = _rollout(checkpoint, case, terrain_root / case, folder)
        result = json.loads(metrics.read_text())
        passed = result["route_completed"] and not result["fell"]
        if case.startswith("obstacles"):
            passed &= result["obstacle_clearance"]["first_all_feet_clear_s"] is not None
        paired_rows = 0
        peak_delta_m = None
        if result["first_obstacle_contact"] is not None:
            paired = folder / f"{case}-paired.csv"
            comparison = subprocess.run(
                [
                    sys.executable,
                    "tools/compare_pre_contact.py",
                    "--obstacle-metrics",
                    str(metrics),
                    "--obstacle-trajectory",
                    str(velocity),
                    "--obstacle-feet",
                    str(feet),
                    "--control-trajectory",
                    str(flat_speed),
                    "--control-feet",
                    str(flat_feet),
                    "--output",
                    str(paired),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            pair = json.loads(comparison.stdout)
            paired_rows = pair["paired_foot_samples"]
            with paired.open(newline="") as stream:
                peak_delta_m = max(
                    (
                        abs(float(row[f"delta_{axis}_m"]))
                        for row in csv.DictReader(stream)
                        for axis in "xyz"
                    ),
                    default=None,
                )
        outcomes[case] = {
            "passed": passed,
            "metrics": result,
            "paired_foot_samples": paired_rows,
            "peak_pre_contact_delta_m": peak_delta_m,
        }
    return outcomes


def test_history_control_experiment(tmp_path, capsys):
    outputs = tmp_path / "history-control"
    outputs.mkdir()
    (outputs / "scenes").mkdir()
    terrain_root = tmp_path / "terrains"
    generate_terrain(terrain_root / "flat", "flat")
    for case in CASES:
        metadata = json.loads((FIXTURE / f"{case}.json").read_text())
        generate_terrain(
            terrain_root / case,
            metadata["terrain"],
            metadata["split"],
            seed=metadata["seed"],
            parameter_overrides=metadata["parameters"],
        )
        shutil.copyfile(terrain_root / case / "terrain.json", outputs / "scenes" / f"{case}.json")
    shutil.copyfile(FIXTURE / "cross.json", outputs / "cross.json")
    source = FIXTURE / "policy-0200.pt"
    config = outputs / "training.toml"
    base_settings = Path("configs/rough-terrain-curriculum.toml").read_text()
    config.write_text(
        base_settings
        + "\n[training]\ncheckpoint_every = 25\n"
        + "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
    )
    baseline = _evaluate(source, terrain_root, outputs / "source")
    all_results = {"source": baseline}
    for arm in ("mlp", "window"):
        run = outputs / arm
        options = (
            ["--actor-history", "window", "--history-size", "6", "--init-window-from-mlp"]
            if arm == "window"
            else []
        )
        with capsys.disabled():
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--locked",
                    "--extra",
                    "genesis",
                    "go2-genesis-train",
                    "--device",
                    "cpu",
                    "--seed",
                    "1",
                    "--num-envs",
                    "32",
                    "--rollout-steps",
                    "24",
                    "--iterations",
                    "100",
                    "--config",
                    str(config),
                    "--init-policy",
                    str(source),
                    "--output",
                    str(run),
                    *options,
                ],
                check=True,
            )
        results = {}
        for iteration in SAVES:
            checkpoint = run / f"policy-{iteration:04d}.pt"
            traces = run / f"replay-{iteration:04d}"
            results[str(iteration)] = _evaluate(checkpoint, terrain_root, traces)
            if iteration not in (25, 100):
                shutil.rmtree(traces)
                checkpoint.unlink()
        all_results[arm] = results
    (outputs / "summary.json").write_text(json.dumps(all_results, indent=2, allow_nan=False))
    archive = tmp_path / "history-control.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(outputs, arcname=outputs.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
