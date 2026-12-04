"""Preserve the hosted posture experiment and its replay output."""

import base64
import json
import os
import subprocess
import tarfile
from pathlib import Path

FIXTURE = Path(__file__).with_name("scaled_height_fixture")


def test_scaled_height_reward_pilot(tmp_path, capsys):
    output = tmp_path / "scaled-flat-height-reward"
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
                str(output),
            ],
            check=True,
            timeout=2400,
            env=os.environ | {"MUJOCO_GL": "egl"},
        )
        training = output / "four-training"
        config = json.loads((training / "config.json").read_text())
        assert config["environment"]["base_height"] == 30.0
        assert config["environment"]["base_height_target_m"] == 0.25
        final = json.loads((training / "training.jsonl").read_text().splitlines()[-1])
        assert final["transitions"] == 614_400
        results = json.loads((output / "summary.json").read_text())
        assert len(results) == 4
        assert (output / "four-replay" / "policy-0200" / "initial-stop.mp4").stat().st_size > 0
        archive = tmp_path / "scaled-flat-height-reward.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(output, arcname=output.name)
        payload = base64.b64encode(archive.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
