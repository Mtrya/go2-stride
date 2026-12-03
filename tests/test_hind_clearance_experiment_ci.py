"""Run the paired CPU pilot and archive the simulator traces."""

import base64
import csv
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from go2_stride.mujoco import eval as evaluator
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("hind_clearance_fixture")
CASES = ("stairs-1", "stairs-2", "obstacles-1", "flat")


def replay(checkpoint, scenes, output, monkeypatch, probe):
    output.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        options = [
            str(checkpoint),
            "--terrain-dir",
            str(scenes / case),
            "--schedule",
            str(FIXTURE / "cross.json"),
            "--track-obstacle-contact",
            "--metrics-out",
            str(output / f"{case}.json"),
            "--trajectory-out",
            str(output / f"{case}-velocity.csv"),
            "--foot-trajectory-out",
            str(output / f"{case}-feet.csv"),
        ]
        active = []

        def observed_sim(*args, **kwargs):
            sim = probe(*args, **kwargs)
            active.append(sim)
            return sim

        with monkeypatch.context() as patch:
            if case == "stairs-1":
                patch.setattr(evaluator, "Go2MuJoCoSim", observed_sim)
            assert evaluator.main(options) == 0
        if active:
            with (output / "stairs-1-physics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "rr_x_m", "rr_y_m", "rr_z_m", "world_contacts"))
                writer.writerows(active[0].rows)


def test_paired_hind_clearance_training(tmp_path, monkeypatch, capsys):
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "pytest",
                "-q",
                "tests/test_genesis_terrain.py::test_stair_clearance_cost_at_the_final_tread",
            ],
            check=True,
        )
    sys.path.insert(0, str(FIXTURE))
    try:
        from released_tread_collector import RightRearProbe
    finally:
        sys.path.pop(0)

    output = tmp_path / "hind-clearance-experiment"
    output.mkdir()
    scenes = tmp_path / "scenes"
    generate_terrain(scenes / "flat", "flat")
    (output / "scenes").mkdir()
    for case in CASES[:-1]:
        info = json.loads((FIXTURE / f"{case}.json").read_text())
        generate_terrain(
            scenes / case,
            info["terrain"],
            info["split"],
            seed=info["seed"],
            parameter_overrides=info["parameters"],
        )
        shutil.copyfile(scenes / case / "terrain.json", output / "scenes" / f"{case}.json")
    shutil.copyfile(FIXTURE / "cross.json", output / "cross.json")
    source = FIXTURE / "policy-0150.pt"
    replay(source, scenes, output / "source", monkeypatch, RightRearProbe)
    settings = Path("configs/rough-terrain-balanced-commands.toml").read_text()
    for arm, weight in (("control", 0), ("clearance", 10)):
        config = output / f"{arm}.toml"
        config.write_text(
            settings.replace("[environment]", f"[environment]\nstair_hind_clearance = {weight}")
            + "\n[training]\ncheckpoint_every = 20\n"
            + "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
        )
        run = output / arm
        with capsys.disabled():
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--locked",
                    "--extra",
                    "genesis",
                    "python",
                    str(Path(__file__).resolve()),
                    str(output / f"{arm}-exposure.json"),
                    "--device",
                    "cpu",
                    "--seed",
                    "1",
                    "--num-envs",
                    "32",
                    "--rollout-steps",
                    "24",
                    "--iterations",
                    "40",
                    "--config",
                    str(config),
                    "--init-policy",
                    str(source),
                    "--output",
                    str(run),
                ],
                check=True,
            )
        for iteration in (20, 40):
            replay(
                run / f"policy-{iteration:04d}.pt",
                scenes,
                run / f"replay-{iteration:04d}",
                monkeypatch,
                RightRearProbe,
            )
    shutil.copyfile(Path(__file__), output / Path(__file__).name)
    shutil.copyfile(FIXTURE / "released_tread_collector.py", output / "released_tread_collector.py")
    archive = tmp_path / "hind-clearance-experiment.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")


def train_with_exposure():
    import torch

    from go2_stride.genesis.env import Go2VelocityTracking
    from go2_stride.genesis.train import main

    original_cost = Go2VelocityTracking._hind_clearance_cost
    exposure = None

    def measure_cost(self, *args):
        nonlocal exposure
        cost = original_cost(self, *args)
        sample = torch.stack(((cost > 0).sum(), cost.sum()))
        exposure = sample if exposure is None else exposure + sample
        return cost

    Go2VelocityTracking._hind_clearance_cost = measure_cost
    result = main(sys.argv[2:])
    positive_steps, total_cost = (0, 0) if exposure is None else exposure.tolist()
    Path(sys.argv[1]).write_text(
        json.dumps({"penalized_stair_control_steps": int(positive_steps), "sum_cost": total_cost})
    )
    return result


if __name__ == "__main__":
    raise SystemExit(train_with_exposure())
