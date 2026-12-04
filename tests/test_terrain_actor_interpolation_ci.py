"""Run the closed-loop comparison on the verified continuation endpoints."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_actor_interpolation_fixture")
DIGESTS = {
    "balanced-0060": "1fa5e61a8092e729328ebc2a284f9521a19a5c8cef82ee5cf4446791887e4724",
    "terrain": "e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc",
    "flat": "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41",
}


def omit_assets(info):
    if info.isdir() and Path(info.name).name == "assets":
        return None
    return info


def test_terrain_actor_interpolation(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-flat-actor-interpolation"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == {
            "source",
            "terrain",
            "terrain-25",
            "terrain-50",
            "terrain-75",
            "flat",
            "flat-15",
            "flat-35",
            "flat-60",
            "flat-80",
        }
        assert all(len(item["flat"]) == len(item["terrain"]) == 10 for item in summary.values())
        assert sum(x["pass"] for x in summary["source"]["terrain"].values()) == 10
        assert sum(x["pass"] for x in summary["terrain"]["terrain"].values()) == 9
        assert sum(x["pass"] for x in summary["flat"]["flat"].values()) == 6
        assert len(list((output / "weights").glob("*.pt"))) == 7
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "terrain-flat-actor-interpolation.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_assets)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
