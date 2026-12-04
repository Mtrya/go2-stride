"""Capture the replay evidence for the second-obstacle position comparison."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("obstacle_spacing_fixture")
DIGEST = "e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc"


def omit_meshes(info):
    if info.isdir() and Path(info.name).name == "assets":
        return None
    return info


def test_obstacle_second_block_spacing(tmp_path, capsys):
    weights = FIXTURE / "policy-0600.pt"
    assert sha256(weights.read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "obstacle-second-block-spacing"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(weights), str(output)],
            check=True,
            timeout=240,
        )
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"30mm-reference", *(f"55mm-{x:+d}mm" for x in (-60, -30, 0, 30, 60))}
        assert report["30mm-reference"]["clearance"]["first_all_feet_clear_s"] is not None
        assert report["55mm-+0mm"]["clearance"]["first_all_feet_clear_s"] is None
        for label in report:
            assert (output / label / "velocity.csv").stat().st_size > 100
            assert (output / label / "feet.csv").stat().st_size > 100
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0600.pt\n")
        archive_path = tmp_path / "obstacle-second-block-spacing.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_meshes)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
