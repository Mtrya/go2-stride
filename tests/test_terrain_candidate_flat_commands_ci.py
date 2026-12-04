"""Train matched terrain continuations with two flat command samplers."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_candidate_flat_commands_fixture")
DIGEST = "e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc"


def omit_reproducible_meshes(info):
    if Path(info.name).name == "assets" and info.isdir():
        return None
    return info


def test_terrain_candidate_flat_commands(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0600.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "terrain-candidate-flat-commands"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "run.py"),
                str(FIXTURE),
                str(output),
            ],
            check=True,
            timeout=2600,
        )
        expected = {"source"}
        configs = []
        for arm, fraction in (("control", 1 / 3), ("balanced", 0.0)):
            config = json.loads((output / arm / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0600.pt"
            assert config["terrain"]["flat_envs_per_group"] == 3
            assert config["ppo"]["actor_learning_rate_multiplier"] == 0.25
            environment = config["environment"]
            assert environment.pop("command_anchor_fraction") == fraction
            for key in (
                "command_ranges",
                "command_min_abs_vx_m_s",
                "command_min_abs_vy_m_s",
                "command_mode_weights",
            ):
                environment.pop(key)
            configs.append(config)
            logs = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert len(logs) == 60 and logs[-1]["transitions"] == 69_120
            for row in logs:
                assert [sum(levels) for levels in row["terrain"]["level_counts"]] == [24, 8, 8, 8]
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == expected
        for label in expected:
            flat = json.loads((output / "flat" / label / "summary.json").read_text())
            terrain = json.loads((output / "terrain" / label / "summary.json").read_text())
            assert len(flat) == terrain["total"] == 10
            assert terrain["split"] == "development" and terrain["seed"] == 103

        for name in (
            "run.py",
            "rough-terrain-scaled-curriculum.toml",
            "flat-ground-scaled-all-axes.toml",
        ):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0600.pt\n")
        archive_path = tmp_path / "terrain-candidate-flat-commands.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
