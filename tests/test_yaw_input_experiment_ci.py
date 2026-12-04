"""Verify and retain the matched yaw-observation pilot on the Linux runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("yaw_input_fixture")
DIGEST = "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41"


def test_matched_yaw_input(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0030.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-yaw-input"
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
        matched_configs = []
        first_rollouts = []
        for arm, yaw_scale, source in (
            ("control", 0.25, "policy-0030.pt"),
            ("yaw-scale-1.0", 1.0, "yaw-scale-1.0-initial.pt"),
        ):
            training = output / arm
            config = json.loads((training / "config.json").read_text())
            assert config.pop("initial_checkpoint") == source
            assert config["control"]["observation_scales"]["command"].pop() == yaw_scale
            matched_configs.append(config)
            rows = [
                json.loads(line) for line in (training / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            for mode in ("turn_left", "turn_right", "combined"):
                assert sum(row["command_step_counts"][mode] for row in rows) > 0
            first_rollouts.append(rows[0])
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert matched_configs[0] == matched_configs[1]
        assert first_rollouts[0]["command_step_counts"] == first_rollouts[1]["command_step_counts"]
        for a, b in zip(*(row["tracking_rmse"] for row in first_rollouts), strict=True):
            assert abs(a - b) < 1e-6
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for name in expected:
            assert len(json.loads((output / "replay" / name / "summary.json").read_text())) == 10
        for name in ("run.py", "three-axis.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0030.pt\n")
        archive_path = tmp_path / "scaled-flat-yaw-input.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
