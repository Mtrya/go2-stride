"""Train and replay two ordinary Go2 checkpoints from the same Genesis labels."""

import base64
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_combined_student_fixture")
DIGESTS = {
    "narrow.pt": "43a4e3274ceb80d03d8fe217ad47894bef456f355005ef76f72410f11869336c",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "source-300.pt": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def check_trial(output, rounds, count):
    config = json.loads((output / "config.json").read_text())
    manifest = json.loads((output / "scenes.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    assert config["history_frames"] == 13 and config["teacher_parity_max"] <= 2e-5
    assert len(config["rounds"]) == rounds and len(manifest["commands"]) == count
    assert tuple(report) == ("teacher", "frame", "window")
    assert all(arm.keys() == manifest["commands"].keys() for arm in report.values())
    sizes = [sum(round_info["samples"]) for round_info in config["rounds"]]
    assert all(a < b for a, b in zip(sizes, sizes[1:]))
    for name in ("frame", "window"):
        assert (output / "training" / f"{name}-{rounds}.pt").is_file()
        entry = json.loads((output / f"entry-{name}.json").read_text())
        assert entry["finite"] and entry["total_steps"] == 20 and entry["completed_steps"] > 0


def test_genesis_combined_student(tmp_path, capsys):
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
    env = os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"}
    smoke = tmp_path / "smoke"
    output = tmp_path / "genesis-combined-student"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=600, env=env)
        check_trial(smoke, 1, 12)
        print("GO2_COMBINED_STUDENT smoke OK; Genesis training started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=2400, env=env)
        check_trial(output, 3, 79)
        videos = list(output.glob("*/*.mp4"))
        assert len(videos) == 4 and all(path.stat().st_size > 0 for path in videos)
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-combined-student.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
