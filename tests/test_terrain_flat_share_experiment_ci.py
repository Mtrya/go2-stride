"""Train the development-only terrain batch mix and retain replay evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_flat_share_fixture")
DIGEST = "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41"


def omit_reproducible_meshes(info):
    if Path(info.name).name == "assets" and info.isdir():
        return None
    return info


def test_terrain_flat_share(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0030.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "terrain-flat-share"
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
        for arm, ratio, batch_counts in (
            ("flat-quarter", 1, [12, 12, 12, 12]),
            ("flat-half", 3, [24, 8, 8, 8]),
        ):
            config = json.loads((output / arm / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0030.pt"
            assert config["terrain"].pop("flat_envs_per_group") == ratio
            configs.append(config)
            logs = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert len(logs) == 60 and logs[-1]["transitions"] == 69_120
            for row in logs:
                assert [sum(levels) for levels in row["terrain"]["level_counts"]] == batch_counts
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == expected
        for label in expected:
            flat = json.loads((output / "flat" / label / "summary.json").read_text())
            terrain = json.loads((output / "terrain" / label / "summary.json").read_text())
            assert len(flat) == terrain["total"] == 10
            assert terrain["split"] == "development" and terrain["seed"] == 103
        assert len(summary["source"]["passed_flat_routes"]) == 6

        for name in ("run.py", "rough-terrain-scaled-curriculum.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0030.pt\n")
        archive_path = tmp_path / "terrain-flat-share.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
