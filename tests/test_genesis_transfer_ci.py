"""Run the matched-simulator teacher check and retain the raw trace."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_transfer_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "fixed-2.pt": "f83c1d887544314123f0236ef66b7d36462ee288d5f034c9d09a5d8bf38ac158",
    "student-2.pt": "a0919d20c33705623b1cef478ce4bb9db13bf816839a9631c41cb67fe3b46000",
}


def test_genesis_transfer(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    command = [
        "uv",
        "run",
        "--locked",
        "--extra",
        "genesis",
        "python",
        str(FIXTURE / "run.py"),
        str(FIXTURE),
    ]
    smoke = tmp_path / "smoke"
    output = tmp_path / "genesis-transfer"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=400)
        data = json.loads((smoke / "summary.json").read_text())
        assert data["teacher"]["mujoco"]["right-040"]["pass_motion"]
        print("GO2_GENESIS_TRANSFER smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1200)
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"teacher", "fixed-2", "student-2"}
        for simulators in report.values():
            assert set(simulators) == {"genesis", "mujoco"}
            for cases in simulators.values():
                assert len(cases) == 8
        assert len(list(output.glob("*-*.json"))) == 48
        for name in ("run.py", "yaw_replay.py", "transfer_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "genesis-transfer.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
