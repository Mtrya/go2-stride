"""Run the matched offline Actor fits and retain their original rollout data."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_stop_checkpoint_blend_fixture")
DIGESTS = {
    "uniform-0250": "5c767364727da0fdc63ec80ecf80d97dc1112efcb29a2175c8254b38246ee962",
    "uniform-0500": "76f3d033458ce151f7182b121813877309f16df0d657fefc919aad0dbe16edaf",
}


def omit_reproducible_meshes(info):
    if Path(info.name).name == "assets" and info.isdir():
        return None
    return info


def test_terrain_stop_checkpoint_blend(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-stop-checkpoint-blend"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        expected = {"source", "late", "blend-25", "blend-50", "blend-75"}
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
        path = tmp_path / "terrain-stop-checkpoint-blend.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
