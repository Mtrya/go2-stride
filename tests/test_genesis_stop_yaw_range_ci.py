"""Run and archive the fixed Go2 right-yaw range comparison."""

import base64
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_yaw_range_fixture")
DIGESTS = {
    "narrow.pt": "43a4e3274ceb80d03d8fe217ad47894bef456f355005ef76f72410f11869336c",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
}


def check_trial(output, expected_routes):
    manifest = json.loads((output / "scenes.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    assert len(manifest["commands"]) == expected_routes
    assert set(report) == {"direct-yaw", "onset-025", "onset-030"}
    assert all(record.keys() == manifest["commands"].keys() for record in report.values())
    assert all(
        outcome["rollout"]["finite"] for record in report.values() for outcome in record.values()
    )
    fixed = [*manifest["terrain"], "pure-standing-right-040"]
    if expected_routes > 10:
        fixed += ["pure-after-forward-right-040", "pure-after-backward-right-040"]
    for route in fixed:
        for suffix in (".csv", "-feet.csv", "-actions.csv"):
            filename = f"{route}{suffix}"
            expected = (output / "direct-yaw" / filename).read_bytes()
            for arm in ("onset-025", "onset-030"):
                assert (output / arm / filename).read_bytes() == expected, (arm, filename)


def test_genesis_stop_yaw_range(tmp_path, capsys):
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
    output = tmp_path / "genesis-stop-yaw-range"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=360)
        check_trial(smoke, 10)
        print("GO2_STOP_YAW_RANGE smoke OK; full comparison started", flush=True)
        subprocess.run(
            [*command, str(output)],
            check=True,
            timeout=1500,
            env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        )
        check_trial(output, 73)
        videos = list(output.glob("*/*.mp4"))
        assert len(videos) == 6 and all(path.stat().st_size > 10000 for path in videos)
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-stop-yaw-range.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
