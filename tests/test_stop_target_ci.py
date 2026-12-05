"""Exercise the matched stop experiment in MuJoCo and collect its evidence."""

import base64
import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("stop_target_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "stop-stratified-2.pt": "613846c39b8bc2b6b9e97884a7940d9ba6ee735b51e5ed9eea61260bed6d162b",
}


def post_motion_flags(schedule, period):
    moved = False
    flags = []
    for segment in schedule:
        stationary = not any(segment[key] for key in ("vx_m_s", "vy_m_s", "wz_rad_s"))
        moved |= not stationary
        flags.extend([moved and stationary] * round(segment["duration_s"] / period))
    return flags


def check_pairs(output, number_of_routes):
    manifest = json.loads((output / "scenes.json").read_text())
    report = json.loads((output / "summary.json").read_text())
    routes = manifest["commands"]
    assert len(routes) == number_of_routes
    assert len(report) == 6 and all(set(arm) == set(routes) for arm in report.values())
    for route, schedule in routes.items():
        flags = post_motion_flags(schedule, manifest["period_s"])
        prefix = flags.index(True)
        for model in ("teacher", "student"):
            reference = output / f"{model}-learned"
            for mode, ramp in (("learned", 0), ("nominal-024s", 12), ("nominal-050s", 25)):
                label = f"{model}-{mode}"
                path = output / label
                steps = report[label][route]["rollout"]["completed_steps"]
                assert steps <= len(flags)
                for suffix, scale in ((".csv", 1), ("-feet.csv", 4), ("-actions.csv", 1)):
                    file_name = f"{route}{suffix}"
                    actual = (path / file_name).read_bytes().splitlines()
                    expected = (reference / file_name).read_bytes().splitlines()
                    assert len(actual) == 1 + scale * steps
                    assert actual[: 1 + scale * prefix] == expected[: 1 + scale * prefix]
                with (path / f"{route}-actions.csv").open(newline="") as stream:
                    actions = list(csv.DictReader(stream))
                last_tick = None
                for tick, (row, scheduled) in enumerate(zip(actions, flags, strict=False)):
                    active = row["uses_nominal"] == "True"
                    assert active == (bool(ramp) and scheduled)
                    if not active:
                        last_tick = None
                    elif last_tick is None:
                        last_tick = tick
                        assert float(row["action_delta"]) <= 1e-6
                    elif tick - last_tick >= ramp:
                        assert all(float(row[f"action_{axis}"]) == 0.0 for axis in range(12))


def test_stop_target(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    command = [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE)]
    smoke = tmp_path / "smoke"
    output = tmp_path / "stop-target"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=300)
        check_pairs(smoke, 4)
        print("GO2_STOP_TARGET smoke OK; full comparison started", flush=True)
        subprocess.run(
            [*command, str(output), "--video"],
            check=True,
            timeout=1200,
            env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        )
        check_pairs(output, 47)
        assert len(list(output.glob("*/*.mp4"))) == 4
        for name in ("run.py", "yaw_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "stop-target.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}", flush=True)
