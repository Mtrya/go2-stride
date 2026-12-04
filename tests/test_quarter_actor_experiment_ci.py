"""Run the matched Actor step-size pilot and keep original evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("quarter_actor_fixture")
DIGEST = "ae883214a88fbb3c077552601466ff3b9656652ddf7960f35c7dff97037f15d5"


def test_matched_actor_rate(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0020.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-quarter-actor"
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
        for arm, multiplier in (("control", 1.0), ("quarter-actor", 0.25)):
            directory = output / arm
            rows = [
                json.loads(row) for row in (directory / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 60 and rows[-1]["transitions"] == 92_160
            assert all(
                row["actor_learning_rate"] == multiplier * row["learning_rate"] for row in rows
            )
            config = json.loads((directory / "config.json").read_text())
            assert config["initial_checkpoint"] == "policy-0020.pt"
            assert config["ppo"].pop("actor_learning_rate_multiplier") == multiplier
            configs.append(config)
            expected.update(f"{arm}-policy-{step:04d}" for step in (20, 40, 60))
        assert configs[0] == configs[1]
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == expected
        drift = summary["source"]["joint_target_drift_rad"]
        assert len(drift) == 8 and all(max(value.values()) == 0 for value in drift.values())
        for name in ("run.py", "stance.toml"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0020.pt\n")
        archive_path = tmp_path / "scaled-flat-quarter-actor.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
