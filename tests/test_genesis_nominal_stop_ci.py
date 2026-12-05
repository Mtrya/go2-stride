"""Run the paired nominal-stop label training and export the shared evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_nominal_stop_fixture")
SHA256 = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "stop-stratified-2.pt": "613846c39b8bc2b6b9e97884a7940d9ba6ee735b51e5ed9eea61260bed6d162b",
}


def check_run(output, rounds, updates, route_count):
    paired = json.loads((output / "genesis-paired.json").read_text())
    log = json.loads((output / "training" / "log.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    assert len(paired) == len(log) == rounds
    assert len(list((output / "training").glob("*.pt"))) == 2 * rounds
    for entry in log:
        assert sum(entry["sampled"]) == updates * 256
        assert all(count >= 32 * updates for count in entry["sampled"][:3])
        assert set(entry["rmse"]) == {"learned", "nominal"}
        assert len(entry["indices_sha256"]) == 64
    assert set(report) == {"start", "learned-2", "nominal-2"} | (
        {"learned-4", "nominal-4"} if rounds == 4 else set()
    )
    assert all(len(rollouts) == route_count for rollouts in report.values())


def test_genesis_nominal_stop(tmp_path, capsys):
    for name, digest in SHA256.items():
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
    output = tmp_path / "genesis-nominal-stop"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=480)
        check_run(smoke, 2, 2, 4)
        print("GO2_GENESIS_NOMINAL smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1800)
        check_run(output, 4, 150, 47)
        for name in (
            "run.py",
            "stop_replay.py",
            "stratified.py",
            "unified_replay.py",
            "yaw_replay.py",
        ):
            shutil.copyfile(FIXTURE / name, output / name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in SHA256.items())
        )
        bundle = tmp_path / "genesis-nominal-stop.tar.gz"
        with tarfile.open(bundle, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(bundle.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}", flush=True)
