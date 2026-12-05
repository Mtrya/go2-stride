"""Run a fixed-budget Go2 turning comparison with archived trajectories."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_yaw_fixture")
DIGESTS = {
    "narrow.pt": "43a4e3274ceb80d03d8fe217ad47894bef456f355005ef76f72410f11869336c",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
}


def check_trial(output, routes):
    report = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "scenes.json").read_text())
    config = json.loads((output / "config.json").read_text())
    assert config["reflection_probes"] == 64
    assert set(report) == {"baseline", "direct-yaw", "mirrored-yaw"}
    assert len(manifest["commands"]) == routes
    assert all(arm.keys() == manifest["commands"].keys() for arm in report.values())
    assert all(item["rollout"]["finite"] for group in report.values() for item in group.values())
    for route in ("terrain-obstacles-55mm", "terrain-obstacles-55mm-6s"):
        for suffix in (".csv", "-feet.csv", "-actions.csv"):
            filename = f"{route}{suffix}"
            baseline = (output / "baseline" / filename).read_bytes()
            for arm in ("direct-yaw", "mirrored-yaw"):
                assert (output / arm / filename).read_bytes() == baseline, (arm, filename)


def test_genesis_stop_yaw(tmp_path, capsys):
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
    output = tmp_path / "genesis-stop-yaw"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=300)
        check_trial(smoke, 8)
        print("GO2_STOP_YAW smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1200)
        check_trial(output, 55)
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-stop-yaw.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
