"""Recover the native fall criteria from a reset-aware replay."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from math import isclose
from pathlib import Path

FIXTURE = Path(__file__).with_name("stair_termination_fixture")
SOURCE_DIGEST = "905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21"


def test_stair_landing_termination(tmp_path, capsys):
    checkpoint = FIXTURE / "policy-0150.pt"
    assert sha256(checkpoint.read_bytes()).hexdigest() == SOURCE_DIGEST
    config = Path("configs/rough-terrain-balanced-commands.toml")
    output = tmp_path / "stair-landing-termination"
    archive_path = tmp_path / "stair-landing-termination.tar.gz"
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
                str(checkpoint),
                str(config),
                str(output),
                "0.75",
            ],
            check=True,
            timeout=480,
        )
        result = json.loads((output / "summary.json").read_text())
        assert len(result["cases"]) == 6
        primary = next(
            case
            for case in result["cases"]
            if case["spawn"] == "platform-far" and case["target_vx_m_s"] == 0.34
        )
        assert isclose(primary["end_time_s"], 2.24, abs_tol=0.06)
        assert primary["end_trigger"]
        assert primary["first_lower_support_s"]["RL"] is None
        assert primary["first_lower_support_s"]["RR"] is None
        for foot, time in (("FL", 1.74), ("FR", 1.84)):
            assert isclose(primary["first_lower_support_s"][foot], time, abs_tol=0.04)

        shutil.copyfile(FIXTURE / "measure.py", output / "measure.py")
        shutil.copyfile(config, output / config.name)
        (output / "source-sha256.txt").write_text(f"{SOURCE_DIGEST}  policy-0150.pt\n")
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
