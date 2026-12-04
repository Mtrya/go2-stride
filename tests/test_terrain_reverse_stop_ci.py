"""Run the matched-state reverse-to-stop replay and save its raw trajectories."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_reverse_stop_fixture")
DIGESTS = {
    "source": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "flat-three": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
    "full-0250": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "full-0500": "f4e6f80055cb42b25bea78d731c64be96da2b73c1cd6baed73d8deb79fd06bd9",
    "terrain": "e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc",
    "flat-35": "a1e96a8b6b56549b9abc08e6dcc32e7ed382843a82622b3e087eabb893b8bd2e",
}


def test_terrain_reverse_stop(tmp_path, capsys):
    for label, digest in DIGESTS.items():
        actual = sha256((FIXTURE / f"{label}.pt").read_bytes()).hexdigest()
        assert actual == digest, f"{label}.pt: expected SHA-256 {digest}, got {actual}"
    output = tmp_path / "terrain-reverse-stop"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=400,
        )
        scores = json.loads((output / "summary.json").read_text())
        assert set(scores) == {"demonstration", "full-0250", "full-0500"}
        for label, routes in scores.items():
            assert set(routes) == {
                "backward",
                "backward-lower",
                "backward-after-forward",
            }
            for route, stops in routes.items():
                assert set(stops) == {"control", "terrain", "flat-35"}
                for stopper, case in stops.items():
                    path = output / label / route / stopper
                    assert (path / "trajectory.csv").is_file() and (path / "feet.csv").is_file()
                    end = 700 if route == "backward-after-forward" else 350
                    assert case["stop_start_tick"] == end
                    assert case["rollout"]["total_steps"] == end + 300
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "terrain-reverse-stop.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
