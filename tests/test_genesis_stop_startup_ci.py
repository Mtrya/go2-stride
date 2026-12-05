"""Compare startup-preserving policies and archive their MuJoCo replays."""

import base64
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_startup_fixture")
DIGEST = "43a4e3274ceb80d03d8fe217ad47894bef456f355005ef76f72410f11869336c"
ARMS = {"base", "always", "after-motion", "after-motion-delay"}


def check_trial(output, routes):
    report = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "scenes.json").read_text())
    assert len(manifest["commands"]) == routes
    assert set(report) == ARMS
    assert all(group.keys() == manifest["commands"].keys() for group in report.values())
    period = manifest["period_s"]
    terrain = "terrain-obstacles-55mm"
    for name in (terrain, f"{terrain}-6s", "pure-standing-right-040", "right-040-restart"):
        schedule = manifest["commands"][name]
        has_moved = False
        prefix = 0
        for segment in schedule:
            moving = any(segment[key] for key in ("vx_m_s", "vy_m_s", "wz_rad_s"))
            if has_moved and not moving:
                break
            has_moved |= moving
            prefix += round(segment["duration_s"] / period)
        for suffix, per_step in ((".csv", 1), ("-feet.csv", 4), ("-actions.csv", 1)):
            length = 1 + prefix * per_step
            filename = f"{name}{suffix}"
            expected = (output / "base" / filename).read_bytes().splitlines()
            assert len(expected) >= length
            for arm in ("after-motion", "after-motion-delay"):
                actual = (output / arm / filename).read_bytes().splitlines()
                assert len(actual) >= length and actual[:length] == expected[:length], (arm, name)
    assert all(
        result["rollout"]["finite"] for group in report.values() for result in group.values()
    )


def test_genesis_stop_startup(tmp_path, capsys):
    assert sha256((FIXTURE / "narrow.pt").read_bytes()).hexdigest() == DIGEST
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
    output = tmp_path / "genesis-stop-startup"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=300)
        check_trial(smoke, 8)
        print("GO2_STOP_STARTUP smoke OK; full comparison started", flush=True)
        subprocess.run(
            [*command, str(output), "--video"],
            check=True,
            timeout=1200,
            env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        )
        check_trial(output, 55)
        for arm in ("base", "after-motion"):
            assert (output / arm / "terrain-obstacles-55mm.mp4").stat().st_size > 0
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(f"{DIGEST}  narrow.pt\n")
        package = tmp_path / "genesis-stop-startup.tar.gz"
        with tarfile.open(package, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(package.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
