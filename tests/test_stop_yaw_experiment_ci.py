"""Run the stop-yaw comparison and archive the original episode traces."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("stop_yaw_fixture")
DIGEST = "be26d9c3cb28fcc16b76ef904c2163f713111995a85fc47df838b78b73ae532d"


def test_matched_stop_yaw(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0060.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-stop-yaw"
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
        for arm, scale in (("control", None), ("stop-yaw-025", 0.025)):
            directory = output / arm
            rows = [
                json.loads(line) for line in (directory / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            for mode in ("stop", "turn_right", "turn_left", "combined"):
                assert sum(row["command_step_counts"][mode] for row in rows) > 0
            config = json.loads((directory / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0060.pt"
            assert config["environment"].pop("stop_yaw_error_scale") == scale
            configs.append(config)
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for name in expected:
            assert len(json.loads((output / "replay" / name / "summary.json").read_text())) == 10
        for name in ("run.py", "stance.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0060.pt\n")
        archive_path = tmp_path / "scaled-flat-stop-yaw.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
