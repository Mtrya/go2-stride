"""Replay reverse-action thresholds and publish the experiment traces."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_reverse_gain_fixture")
DIGESTS = {
    "source.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "student.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
}


def test_terrain_reverse_gain(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        actual = sha256((FIXTURE / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: expected SHA-256 {digest}, got {actual}"
    output = tmp_path / "terrain-reverse-gain"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=500,
        )
        assert json.loads((output / "thresholds.json").read_text()) == [0.30, 0.20, 0.15]
        for label in ("gain-030", "gain-020", "gain-015"):
            for folder, count in (("flat", 10), ("extra", 8)):
                routes = json.loads((output / folder / label / "summary.json").read_text())
                assert len(routes) == count
            assert len(list((output / "extra" / label).glob("*-actions.json"))) == 5
        for name in ("run.py", "blend_replay.py", "backward_fit.py", "evaluate.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "terrain-reverse-gain.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
