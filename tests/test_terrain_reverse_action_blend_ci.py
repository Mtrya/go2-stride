"""Replay frozen-base action blends and publish the experiment traces."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_reverse_action_blend_fixture")
DIGESTS = {
    "source.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "flat-three.pt": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
    "student.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
}


def omit_meshes(info):
    return None if info.isdir() and Path(info.name).name == "assets" else info


def test_terrain_reverse_action_blend(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        actual = sha256((FIXTURE / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: expected SHA-256 {digest}, got {actual}"
    output = tmp_path / "terrain-reverse-action-blend"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=500,
        )
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"source", "flat-three", "student"}
        for label in report:
            terrain = json.loads((output / "terrain" / label / "summary.json").read_text())
            assert terrain["split"] == "development" and terrain["seed"] == 103
            assert len(terrain["scenes"]) == 10
            for folder, count in (("flat", 10), ("extra", 6)):
                routes = json.loads((output / folder / label / "summary.json").read_text())
                assert len(routes) == count
            assert len(list((output / "settling" / label).glob("*.csv"))) == 16
            assert len(list((output / "extra" / label).glob("*-actions.json"))) == 3
        for name in ("run.py", "backward_fit.py", "evaluate.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "terrain-reverse-action-blend.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_meshes)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
