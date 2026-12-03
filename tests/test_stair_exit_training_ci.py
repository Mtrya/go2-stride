"""Matched CPU continuation and training exposure for the platform exit experiment."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("stair_exit_fixture")
CASES = ("stairs-2", "stairs-1", "obstacles-1", "flat")
CONFIG = Path("configs/rough-terrain-balanced-commands.toml")


def trace_training_exposure():
    import torch

    from go2_stride.genesis import env

    class ExitExposure(env.TerrainCurriculum):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reached = torch.zeros(
                (3, len(self.kind)), dtype=torch.bool, device=self.kind.device
            )
            self.visits = torch.zeros(
                (3, self.num_levels), dtype=torch.long, device=self.kind.device
            )
            self.thresholds = self._finish_x.new_tensor([1.81, 3.61, 4.06])[:, None]

        def route_status(self, base_pos):
            crossed, outside = super().route_status(base_pos)
            qualifies = (
                (self.kind == 2)[None, :]
                & (~outside)[None, :]
                & (base_pos[:, 0] >= self.thresholds)
            )
            new_visits = qualifies & ~self.reached
            self.visits.scatter_add_(1, self.level.expand_as(new_visits), new_visits.long())
            self.reached |= qualifies
            return crossed, outside

        def advance(self, done, success):
            super().advance(done, success)
            self.reached &= ~done

        def metrics(self):
            return super().metrics() | {
                "stair_episode_visits_by_level": dict(
                    zip(("old_finish", "platform_edge", "exit_finish"), self.visits.tolist())
                )
            }

    env.TerrainCurriculum = ExitExposure


def _replay(checkpoint, scene_root, output):
    output.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        assert (
            evaluate(
                [
                    str(checkpoint),
                    "--terrain-dir",
                    str(scene_root / case),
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
            )
            == 0
        )


def test_train_stair_exit_comparison(tmp_path, capsys):
    output = tmp_path / "stair-exit-training"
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
    _replay(source, scenes, output / "source")
    settings = CONFIG.read_text()
    for label, distance in (("standard", "0.0"), ("extended", "0.45")):
        config = output / f"{label}.toml"
        config.write_text(
            settings.replace("[terrain]", f"[terrain]\nstair_exit_clearance_m = {distance}")
            + "\n[training]\ncheckpoint_every = 25\n"
            + "\n[ppo]\nlearning_rate = 0.00005\nmax_learning_rate = 0.00005\n"
        )
    commands = [
        "uv",
        "run",
        "--locked",
        "--extra",
        "genesis",
        "python",
        str(Path(__file__).resolve()),
    ]
    for label in ("standard", "extended"):
        with capsys.disabled():
            subprocess.run(
                [
                    *commands,
                    "probe",
                    str(output / f"{label}.toml"),
                    str(source),
                    str(output / f"{label}-initial-exposure.json"),
                ],
                check=True,
            )
    for label in ("standard", "extended"):
        run = output / label
        with capsys.disabled():
            subprocess.run(
                [
                    *commands,
                    "train",
                    "--device",
                    "cpu",
                    "--seed",
                    "1",
                    "--num-envs",
                    "32",
                    "--rollout-steps",
                    "24",
                    "--iterations",
                    "75",
                    "--config",
                    str(output / f"{label}.toml"),
                    "--init-policy",
                    str(source),
                    "--output",
                    str(run),
                ],
                check=True,
            )
        for iteration in (25, 50, 75):
            _replay(run / f"policy-{iteration:04d}.pt", scenes, run / f"replay-{iteration:04d}")
    (output / "test_stair_exit_training_ci.py").write_bytes(Path(__file__).read_bytes())
    archive = tmp_path / "stair-exit-training.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")


def probe(config_path, checkpoint, output):
    import tomllib

    import genesis as gs
    import torch

    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.rl.policy import load_policy

    settings = tomllib.loads(Path(config_path).read_text())
    torch.set_num_threads(min(4, torch.get_num_threads()))
    gs.init(backend=gs.cpu, seed=1)
    try:
        source, control = load_policy(checkpoint)
        env = Go2VelocityTracking(
            32,
            control,
            VelocityTrackingConfig(**settings["environment"]),
            TerrainCurriculumConfig(**settings["terrain"]),
            terrain_seed=1,
        )
        with torch.inference_mode():
            for _ in range(600):
                obs, _ = env.observations()
                env.step(source(obs))
        data = env.terrain.metrics()
        data["definition"] = "Deterministic source actions, 600 steps per environment, seed 1"
        Path(output).write_text(json.dumps(data, indent=2))
    finally:
        gs.destroy()


if __name__ == "__main__":
    trace_training_exposure()
    if sys.argv[1] == "train":
        from go2_stride.genesis.train import main

        raise SystemExit(main(sys.argv[2:]))
    probe(*sys.argv[2:])
