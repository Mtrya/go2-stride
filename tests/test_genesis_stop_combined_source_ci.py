"""Run paired strong-reverse and combined-command development replays."""

import base64
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_combined_source_fixture")
ARMS = ("base", "source-200", "source-300")
DIGESTS = {
    "narrow.pt": "43a4e3274ceb80d03d8fe217ad47894bef456f355005ef76f72410f11869336c",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "source-200.pt": "71894492ec2657963de19e86aae97abbf0d172aa0c004a0257292b1ffac822e7",
    "source-300.pt": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def trial(output, count):
    manifest = json.loads((output / "scenes.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    assert tuple(report) == ARMS
    assert len(manifest["commands"]) == count
    assert all(arm.keys() == manifest["commands"].keys() for arm in report.values())
    assert all(item["rollout"]["finite"] for arm in report.values() for item in arm.values())
    fixed = [route for route in manifest["terrain"] if not route.startswith("terrain-flat")]
    fixed += ["pure-standing-right-040", "right-040-restart"]
    for route in fixed:
        for suffix in (".csv", "-feet.csv", "-actions.csv"):
            relative = f"{route}{suffix}"
            expected = (output / "base" / relative).read_bytes()
            for arm in ARMS[1:]:
                assert (output / arm / relative).read_bytes() == expected, (arm, route, suffix)


def test_genesis_stop_combined_source(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    settings = json.loads((FIXTURE / "experiment.json").read_text())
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
    output = tmp_path / "genesis-stop-combined-source"
    onset = ["--onset", str(settings["onset_rad_s"])]
    with capsys.disabled():
        subprocess.run([*command, str(smoke), *onset, "--smoke"], check=True, timeout=360)
        trial(smoke, 10)
        print("GO2_STOP_COMBINED_SOURCE smoke OK; full comparison started", flush=True)
        subprocess.run(
            [*command, str(output), *onset],
            check=True,
            timeout=1500,
            env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        )
        trial(output, 61)
        assert all(
            (output / arm / "combined-backward-after-backward.mp4").stat().st_size > 10000
            for arm in ARMS
        )
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(FIXTURE / "experiment.json", output / "experiment.json")
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-stop-combined-source.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
