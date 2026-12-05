"""Check the paired movement anchor and preserve its replay archive."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_anchor_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "stop-stratified-2.pt": "613846c39b8bc2b6b9e97884a7940d9ba6ee735b51e5ed9eea61260bed6d162b",
}


def check_trial(output, rounds, updates, count):
    config = json.loads((output / "config.json").read_text())
    log = json.loads((output / "training" / "log.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    assert config["anchor_coefficients"] == {"control": 0.0, "anchor-8": 8.0, "anchor-32": 32.0}
    assert len(log) == rounds and len(list((output / "training").glob("*.pt"))) == 3 * rounds
    for entry in log:
        assert sum(entry["sampled"]) == updates * 256
        assert all(count >= 32 * updates for count in entry["sampled"][:3])
        assert len(entry["indices_sha256"]) == 64
        assert set(entry["fit"]) == set(config["anchor_coefficients"])
        assert all(entry["fit"][arm]["right"] is not None for arm in entry["fit"])
    assert set(report) == {"start", *config["anchor_coefficients"]}
    assert all(len(replays) == count for replays in report.values())
    assert all(item["rollout"]["finite"] for arm in report.values() for item in arm.values())


def test_genesis_stop_anchor(tmp_path, capsys):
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
    output = tmp_path / "genesis-stop-anchor"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=480)
        check_trial(smoke, 2, 2, 6)
        print("GO2_STOP_ANCHOR smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1800)
        check_trial(output, 4, 150, 53)
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-stop-anchor.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
