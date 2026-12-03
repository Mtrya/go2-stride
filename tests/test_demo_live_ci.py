"""Temporary end-to-end check with the published flat-walking checkpoint."""

import base64
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

SCRIPT = Path("tools/demo.py").resolve()
CHECKPOINT = Path(__file__).with_name("demo_flat_walking_fixture.pt")
DIGEST = "21bfb6907ee2648da1e648cba7e119a5ca0e667096d4ceea660f27dda5c13e69"

LIVE = """
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).parent))
import demo

ticks = 0
step = demo.teleop.MuJoCoPolicy.step

def observed_step(self, command):
    global ticks
    state = step(self, command)
    ticks += 1
    return state

with (
    patch.object(demo.teleop, "_keyboard_command", lambda _window: np.array((0.35, 0, 0))),
    patch.object(demo.teleop.MuJoCoPolicy, "step", observed_step),
    patch.object(demo.teleop.glfw, "window_should_close", lambda _window: ticks >= 12),
):
    sys.exit(demo.main(["--preset", "flat-walking", "--session-dir", sys.argv[2]]))
"""


def test_published_demo_real_window_and_replay(tmp_path, capsys):
    from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_go2_scene_path

    cache = tmp_path / "cache"
    shutil.copytree(
        default_go2_scene_path().parent,
        cache / "mujoco_menagerie" / MUJOCO_MENAGERIE_COMMIT / "unitree_go2",
    )
    destination = cache / "demo" / "checkpoints" / f"{DIGEST}.pt"
    destination.parent.mkdir(parents=True)
    shutil.copyfile(CHECKPOINT, destination)
    env = os.environ | {"GO2_STRIDE_CACHE_DIR": str(cache), "LIBGL_ALWAYS_SOFTWARE": "1"}
    session = tmp_path / "flat-walking-live"
    if not (shutil.which("xvfb-run") and shutil.which("xauth")):
        subprocess.run(["sudo", "-n", "apt-get", "install", "-y", "xvfb", "xauth"], check=True)
    with capsys.disabled():
        subprocess.run(
            ["xvfb-run", "-a", sys.executable, "-c", LIVE, str(SCRIPT), str(session)],
            env=env | {"MUJOCO_GL": "glfw"},
            check=True,
            timeout=60,
        )
        subprocess.run(
            [sys.executable, str(SCRIPT), "--replay", str(session)],
            env=env | {"MUJOCO_GL": "egl"},
            check=True,
            timeout=60,
        )
    rows = (session / "trace.jsonl").read_text().splitlines()
    (result,) = json.loads((session / "replay" / "metrics.json").read_text())
    assert result["finite"] and result["completed_steps"] == len(rows) >= 12
    assert (session / "replay" / result["video"]).stat().st_size > 0

    archive = tmp_path / "flat-walking-demo.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(session, arcname=session.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
