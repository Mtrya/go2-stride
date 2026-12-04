"""Run the paired startup-yaw replay using the locked training stack."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("zero_start_fixture")
DIGESTS = {
    "source": "ae883214a88fbb3c077552601466ff3b9656652ddf7960f35c7dff97037f15d5",
    "quarter-0020": "1c026a67102fd3bdaf3bc7648bdd646820075c6d9c65fc324e55fa3b4a4e52cc",
    "quarter-0060": "c7272684c87db04f5f0f834d533bbb1d0b8e78d2adb8eab07508aaef04443c40",
    "control-0060": "49bd3bd8e432a219fd7578813b2bcefad8e36833d221521559800c93fabf6169",
}


def test_zero_start_replay(tmp_path, capsys):
    for label, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{label}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "scaled-flat-zero-start"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "run.py"),
                str(FIXTURE),
                str(output),
            ],
            check=True,
            timeout=900,
        )
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == set(DIGESTS)
        assert len(list(output.glob("*.json"))) == 37
        for label, summary in report.items():
            assert summary["initial_observation_max_difference"] < 1e-6
            assert summary["first_target_max_difference_rad"] < 1e-6
            for simulator in ("genesis", "mujoco"):
                cases = summary[simulator]
                assert set(cases) == {"zero", "forward", "left", "nominal"}
                assert cases["nominal"]["steps"] == 400 and cases["nominal"]["failure"] is None
                assert cases["zero"]["initial_yaw"]["samples"] == 25
            if label in ("source", "quarter-0060"):
                assert set(summary["fixed_targets"]) == {
                    "genesis-targets-in-mujoco",
                    "mujoco-targets-in-genesis",
                }
                for pair in summary["fixed_targets"].values():
                    assert pair["max_target_difference_rad"] < 1e-6
                    assert pair["sender_yaw"]["samples"] == 25
            else:
                assert "fixed_targets" not in summary

        for name in ("run.py", "transfer_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {label}.pt\n" for label, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "scaled-flat-zero-start.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
