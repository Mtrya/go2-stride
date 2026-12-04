"""Run the stop joint-speed experiment and retain its raw trajectories."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_stop_joint_speed_fixture")
DIGEST = "a8e06deb1b3f9ee4325cfe5e2cede7eaf0f79ba3d6d962eafa6c8f1c8510aeb5"
GENESIS_PYTHON = ("uv", "run", "--locked", "--extra", "genesis", "python")


def omit_reproducible_meshes(info):
    if Path(info.name).name == "assets" and info.isdir():
        return None
    return info


def test_terrain_stop_joint_speed(tmp_path, capsys):
    assert sha256((FIXTURE / "terrain-50.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "terrain-stop-joint-speed"
    with capsys.disabled():
        subprocess.run(
            [
                *GENESIS_PYTHON,
                "-m",
                "pytest",
                "-q",
                "tests/test_genesis_transitions.py",
                "-k",
                "stop_joint_speed",
            ],
            check=True,
            timeout=300,
        )
        subprocess.run(
            [*GENESIS_PYTHON, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=2600,
        )
        expected = {"source"}
        configs = []
        for arm, cost in (("control", 0.0), ("stop-joint-speed", 0.03)):
            config = json.loads((output / arm / "config.json").read_text())
            assert config["initial_checkpoint"] == "terrain-50.pt"
            assert config["terrain"]["flat_envs_per_group"] == 3
            assert config["environment"].pop("stop_joint_speed_cost") == cost
            assert config["environment"]["stop_linear_error_scale"] == 0.25
            assert config["ppo"]["actor_learning_rate_multiplier"] == 0.25
            configs.append(config)
            logs = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert len(logs) == 60 and logs[-1]["transitions"] == 69_120
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for label in expected:
            flat = json.loads((output / "flat" / label / "summary.json").read_text())
            terrain = json.loads((output / "terrain" / label / "summary.json").read_text())
            settling = output / "settling" / label
            assert len(flat) == terrain["total"] == 10
            assert terrain["split"] == "development" and terrain["seed"] == 103
            cases = json.loads((settling / "summary.json").read_text())
            assert len(cases) == 8
            for case in cases:
                assert (settling / f"{case}.csv").is_file()
                assert (settling / f"{case}-feet.csv").is_file()

        for name in ("run.py", "balanced.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  terrain-50.pt\n")
        archive_path = tmp_path / "terrain-stop-joint-speed.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
