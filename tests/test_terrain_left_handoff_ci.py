"""Retain matched movement teacher trajectories from the CPU replay."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_left_handoff_fixture")
DIGESTS = {
    "source": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "flat-four": "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41",
    "flat-three": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def test_terrain_left_handoff(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-left-handoff"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=400,
        )
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"source", "flat-four", "flat-three"}
        assert len(report["source"]) == 6
        for label, routes in report.items():
            assert routes.keys() == report["source"].keys()
            for route, case in routes.items():
                if not case["rollout"]["fell"]:
                    assert case["rollout"]["completed_steps"] == case["prefix_steps"] + 350
                assert (output / label / f"{route}.csv").is_file()
                assert (output / label / f"{route}-feet.csv").is_file()
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "terrain-left-handoff.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
