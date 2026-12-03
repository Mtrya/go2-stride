"""Run the stair platform exposure diagnostic on real Genesis CPU."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("stair_platform_fixture")
SOURCE_DIGEST = "905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21"


def test_stair_platform_exposure(tmp_path, capsys):
    source = FIXTURE / "policy-0150.pt"
    assert sha256(source.read_bytes()).hexdigest() == SOURCE_DIGEST
    output = tmp_path / "stair-platform-start"
    config = Path("configs/rough-terrain-balanced-commands.toml")
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "measure.py"),
                str(source),
                str(config),
                str(output),
            ],
            check=True,
        )
    result = json.loads((output / "summary.json").read_text())
    assert len(result["cases"]) == 6
    assert result["stair_parameters"]["stair_rise_m"] == 0.045
    assert all(case["end_condition"] for case in result["cases"])
    shutil.copyfile(FIXTURE / "measure.py", output / "measure.py")
    shutil.copyfile(config, output / config.name)
    (output / "source-sha256.txt").write_text(f"{SOURCE_DIGEST}  policy-0150.pt\n")
    archive = tmp_path / "stair-platform-start.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
