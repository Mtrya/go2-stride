"""Run and retain the lateral stance experiment on the private Linux runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("lateral_stance_fixture")
DIGEST = "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9"


def test_matched_lateral_stance(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0300.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-stance-duration"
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
        configs = []
        expected = {"source"}
        for arm, coefficient in (("control", 0.0), ("stance", 0.3)):
            directory = output / arm
            rows = [
                json.loads(line) for line in (directory / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            for mode in ("left", "right", "combined", "stop"):
                assert sum(row["command_step_counts"][mode] for row in rows) > 0
            config = json.loads((directory / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0300.pt"
            assert config["environment"].pop("lateral_stance_penalty") == coefficient
            configs.append(config)
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for name in expected:
            assert len(json.loads((output / "replay" / name / "summary.json").read_text())) == 10
        for name in ("run.py", "three-axis.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0300.pt\n")
        archive_path = tmp_path / "scaled-flat-stance-duration.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
