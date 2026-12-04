"""Retain matched motion and stop teacher trajectories from the CPU replay."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_stop_handoff_fixture")
DIGESTS = {
    "terrain-50": "a8e06deb1b3f9ee4325cfe5e2cede7eaf0f79ba3d6d962eafa6c8f1c8510aeb5",
    "terrain-source": "e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc",
    "flat-35": "a1e96a8b6b56549b9abc08e6dcc32e7ed382843a82622b3e087eabb893b8bd2e",
}


def test_terrain_stop_handoff(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-stop-handoff"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=400,
        )
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"original", "terrain-source", "flat-35"}
        assert len(report["original"]) == 10
        for label, routes in report.items():
            assert routes.keys() == report["original"].keys()
            for route, case in routes.items():
                if not case["rollout"]["fell"]:
                    assert case["teacher_ticks"] == (300 if len(case["segments"]) == 3 else 100)
                assert (output / label / f"{route}.csv").is_file()
                assert (output / label / f"{route}-feet.csv").is_file()
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "terrain-stop-handoff.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
