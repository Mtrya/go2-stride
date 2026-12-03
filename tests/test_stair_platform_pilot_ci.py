"""Launch the one-time matched pilot on the project's hosted Linux runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("stair_platform_pilot_fixture")
SOURCE_DIGEST = "905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21"


def test_stair_platform_pilot(tmp_path, capsys):
    checkpoint = FIXTURE / "policy-0150.pt"
    assert sha256(checkpoint.read_bytes()).hexdigest() == SOURCE_DIGEST
    output = tmp_path / "stair-platform-pilot"
    archive_path = tmp_path / "stair-platform-pilot.tar.gz"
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
                str(checkpoint),
                "configs/rough-terrain-stair-platform-pilot.toml",
                str(output),
                str(tmp_path),
            ],
            check=True,
            timeout=1500,
        )
        support = json.loads((output / "platform" / "platform-support.json").read_text())
        for arm in ("control", "platform"):
            final = json.loads((output / arm / "training.jsonl").read_text().splitlines()[-1])
            assert final["transitions"] == 69_120
            terrain = final["terrain"]
            assert sum(terrain["level_counts"][2]) == (6 if arm == "platform" else 8)
            if arm == "platform":
                platform = terrain["stair_platform"]
                assert platform["environments"] == 2
                assert platform["crossings"] + platform["failures"] == len(support["episodes"])
            else:
                assert "stair_platform" not in terrain
        assert len(json.loads((output / "summary.json").read_text())) == 10
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "source-sha256.txt").write_text(f"{SOURCE_DIGEST}  policy-0150.pt\n")
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
