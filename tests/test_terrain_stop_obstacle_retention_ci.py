"""Run the matched offline Actor fits and retain their original rollout data."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_stop_obstacle_retention_fixture")
DIGESTS = {
    "terrain-50": "a8e06deb1b3f9ee4325cfe5e2cede7eaf0f79ba3d6d962eafa6c8f1c8510aeb5",
    "flat-35": "a1e96a8b6b56549b9abc08e6dcc32e7ed382843a82622b3e087eabb893b8bd2e",
}


def omit_reproducible_meshes(info):
    if Path(info.name).name == "assets" and info.isdir():
        return None
    return info


def test_terrain_stop_obstacle_retention(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-stop-obstacle-retention"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        config = json.loads((output / "config.json").read_text())
        assert config["rows"]["stop"] == 300 and config["rows"]["held"] == 100
        assert config["rows"]["preserve"] == 4381
        assert config["rows"]["obstacles-30mm"] == 188
        assert config["rows"]["obstacles-55mm"] == 297
        assert config["preservation_batch"] == {
            "uniform": [128, 0, 0],
            "obstacle-focus": [64, 32, 32],
        }
        expected = {"source"}
        for arm in ("uniform", "obstacle-focus"):
            logs = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert logs[-1]["step"] == 500
            assert set(logs[-1]["rmse"]) == {
                "stop",
                "held",
                "preserve",
                "obstacles-30mm",
                "obstacles-55mm",
            }
            expected.update(f"{arm}-policy-{step:04d}" for step in (100, 250, 500))
        assert set(json.loads((output / "summary.json").read_text())) == expected
        for name in expected:
            flat = json.loads((output / "flat" / name / "summary.json").read_text())
            terrain = json.loads((output / "terrain" / name / "summary.json").read_text())
            long_stop = json.loads((output / "settling" / name / "summary.json").read_text())
            assert len(flat) == terrain["total"] == 10
            assert terrain["split"] == "development" and terrain["seed"] == 103
            assert len(long_stop) == 8
        for name in ("run.py", "evaluate.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        path = tmp_path / "terrain-stop-obstacle-retention.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
