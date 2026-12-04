"""Exercise the reward change in real CPU training and keep the raw evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("zero_yaw_cost_fixture")
DIGEST = "ae883214a88fbb3c077552601466ff3b9656652ddf7960f35c7dff97037f15d5"


def test_paired_zero_yaw_cost(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0020.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-zero-yaw-cost"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                "-m",
                "pytest",
                "-q",
                "tests/test_genesis_transitions.py",
                "-k",
                "stop_yaw",
            ],
            check=True,
            timeout=180,
        )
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
        for arm, weight in (("control", 0.0), ("yaw-cost", 2.0)):
            config = json.loads((output / arm / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0020.pt"
            assert config["environment"].pop("stop_yaw_rate_cost") == weight
            assert config["environment"]["stop_yaw_error_scale"] == 0.025
            assert config["ppo"]["actor_learning_rate_multiplier"] == 0.25
            configs.append(config)
            lines = (output / arm / "training.jsonl").read_text().splitlines()
            rows = [json.loads(line) for line in lines]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        assert len(list((output / "genesis").glob("*.json"))) == 28
        assert len(list((output / "mujoco").glob("*/summary.json"))) == 7
        assert set(json.loads((output / "summary.json").read_text())) == expected

        for name in ("run.py", "transfer_replay.py", "quarter-actor.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0020.pt\n")
        archive_path = tmp_path / "scaled-flat-zero-yaw-cost.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
