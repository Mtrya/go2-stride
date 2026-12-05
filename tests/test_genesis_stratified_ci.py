"""Verify the paired sampling experiment and archive its evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stratified_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
}


def check_counts(output, rounds, updates):
    uniform, priority = [
        json.loads((output / "training" / f"{arm}.json").read_text())
        for arm in ("uniform", "stratified")
    ]
    assert len(uniform) == len(priority) == rounds
    for left, right in zip(uniform, priority, strict=True):
        assert left["pool_counts"] == right["pool_counts"]
        assert left["samples_by_terrain"] == right["samples_by_terrain"]
        assert (
            sum(left["sample_counts"].values())
            == sum(right["sample_counts"].values())
            == updates * 256
        )
        assert all(right["sample_counts"][name] >= updates * 32 for name in ("backward", "right"))


def test_genesis_stratified(tmp_path, capsys):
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
    output = tmp_path / "genesis-stratified"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=480)
        check_counts(smoke, 2, 2)
        print("GO2_GENESIS_STRATIFIED smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1800)
        check_counts(output, 4, 150)
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"teacher", "uniform-2", "uniform-4", "stratified-2", "stratified-4"}
        assert all(len(replays) == 41 for replays in report.values())
        for name in ("run.py", "unified_replay.py", "yaw_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "genesis-stratified.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
