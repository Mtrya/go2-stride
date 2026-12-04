"""Run paired continuations and retain the actual training and replay output."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("three_axis_continuation_fixture")
DIGEST = "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41"


def test_matched_three_axis_continuation(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0030.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-three-axis-continuation"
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
        for arm in ("four", "three-axis"):
            training = output / arm
            rows = [
                json.loads(line) for line in (training / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            for mode in ("turn_left", "turn_right", "combined"):
                assert (sum(row["command_step_counts"][mode] for row in rows) > 0) == (
                    arm == "three-axis"
                )
            config = json.loads((training / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0030.pt"
            environment = config["environment"]
            assert environment.pop("command_mode_weights") == (
                [23, 23, 0, 4, 0] if arm == "four" else [18, 18, 6, 4, 4]
            )
            assert environment["command_ranges"].pop() == (
                [0.0, 0.0] if arm == "four" else [-0.6, 0.6]
            )
            configs.append(config)
            expected.update(f"{arm}-policy-{step:04}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for name in expected:
            assert len(json.loads((output / "replay" / name / "summary.json").read_text())) == 10
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        shutil.copyfile(FIXTURE / "stop-025.toml", output / "stop-025.toml")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0030.pt\n")
        archive_path = tmp_path / "scaled-flat-three-axis-continuation.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
