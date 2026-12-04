"""Run the dual-simulator yaw replay and archive the actual per-tick output."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("yaw_replay_fixture")
DIGESTS = {
    "source.pt": "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41",
    "three-axis-0020.pt": "de95ba466751278fc82a1658110f3aa8cd0f37f4d780f8c88f13c93c6394ce50",
    "three-axis-0060.pt": "ba4d4c96d6419133f5d1d5f2d26fcfaf89314f161b1471f3d510317c0fc3ca44",
}


def test_dual_simulator_yaw_replay(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest
    output = tmp_path / "scaled-flat-yaw-replay"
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
            timeout=1200,
        )
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == {Path(name).stem for name in DIGESTS}
        assert len(list(output.glob("*-turn-*.json"))) == 12
        for detail in summary.values():
            assert detail["initial_observation_max_difference"] < 1e-6
            for simulator in ("genesis", "mujoco"):
                assert set(detail[simulator]) == {
                    "zero",
                    "turn-left",
                    "turn-right",
                    "combined-forward",
                    "combined-backward",
                    "nominal",
                }
        for name in ("run.py", "transfer_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "scaled-flat-yaw-replay.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
