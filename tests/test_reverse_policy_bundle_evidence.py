"""Capture the packaged candidate through the regular MuJoCo CLI."""

import base64
import json
import os
import subprocess
import sys
import tarfile
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from go2_stride.mujoco.eval import CommandSegment

FIXTURE = Path(__file__).with_name("reverse_policy_bundle_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
}

RENDER_REPLAY = """
from go2_stride.mujoco import eval as replay

class PreviewVideo(replay.FollowVideo):
    def __init__(self, path, model, frame_period_s):
        super().__init__(path, model, 5 * frame_period_s)
        self.width, self.height = 480, 270
        self.frame = 0

    def write(self, data, base_pos_m):
        if self.frame % 5 == 0:
            super().write(data, base_pos_m)
        self.frame += 1

replay.FollowVideo = PreviewVideo
raise SystemExit(replay.main())
"""


def test_reverse_policy_bundle_evidence(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        actual = sha256((FIXTURE / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: expected SHA-256 {digest}, got {actual}"
    output = tmp_path / "terrain-reverse-bundle"
    output.mkdir()
    checkpoint = output / "reverse-blend.pt"
    with capsys.disabled():
        limits = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess.run(
            [
                sys.executable,
                "-m",
                "go2_stride.mujoco.policy",
                str(FIXTURE / "terrain.pt"),
                str(FIXTURE / "reverse.pt"),
                str(checkpoint),
            ],
            check=True,
            env=limits,
        )
        terrain_command = [
            sys.executable,
            "tools/eval_terrain_candidate.py",
            str(checkpoint),
            str(output / "terrain"),
        ]
        subprocess.run(terrain_command, check=True, timeout=120, env=limits)
        print("GO2_TERRAIN_REVERSE_BUNDLE evaluated development terrains", flush=True)
        stop = CommandSegment(1.0, 0, 0, 0)
        reverse = CommandSegment(6.0, -0.50, 0, 0)
        routes = {
            "backward": (stop, reverse, stop),
            "backward-lower": (stop, CommandSegment(6.0, -0.30, 0, 0), stop),
            "backward-after-forward": (stop, CommandSegment(6.0, 0.50, 0, 0), stop, reverse, stop),
        }
        movement = output / "extra"
        movement.mkdir()
        for name, schedule in routes.items():
            script = movement / f"{name}-schedule.json"
            script.write_text(json.dumps([asdict(phase) for phase in schedule], indent=2) + "\n")
            command = [
                sys.executable,
                "-m",
                "go2_stride.mujoco.eval",
                str(checkpoint),
                "--schedule",
                str(script),
                "--metrics-out",
                str(movement / f"{name}.json"),
                "--trajectory-out",
                str(movement / f"{name}.csv"),
                "--foot-trajectory-out",
                str(movement / f"{name}-feet.csv"),
            ]
            subprocess.run(command, check=True, timeout=60, env=limits)
            print(f"GO2_TERRAIN_REVERSE_BUNDLE evaluated {name}", flush=True)
        cutoff = output / "terrain" / "summary.json"
        status = json.loads(cutoff.read_text())
        assert status["split"] == "development" and status["seed"] == 103
        assert status["passed"] == status["total"] == 10
        render = limits | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "2"}
        rendered = {}
        for name, options in (
            ("obstacles-55mm", ["--terrain-dir", str(output / "terrain/scenes/obstacles-55mm")]),
            ("backward", ["--schedule", str(movement / "backward-schedule.json")]),
        ):
            video = output / f"{name}.mp4"
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        RENDER_REPLAY,
                        str(checkpoint),
                        *options,
                        "--video-out",
                        str(video),
                    ],
                    check=True,
                    timeout=180,
                    env=render,
                )
            except subprocess.TimeoutExpired:
                rendered[name] = "timed out"
            except subprocess.CalledProcessError as error:
                rendered[name] = f"exit {error.returncode}"
            else:
                assert video.stat().st_size > 0
                rendered[name] = "rendered"
            print(f"GO2_TERRAIN_REVERSE_BUNDLE {name}: {rendered[name]}", flush=True)
        (output / "rendering.json").write_text(json.dumps(rendered, indent=2) + "\n")
        marker = sha256(checkpoint.read_bytes()).hexdigest()
        (output / "sha256.txt").write_text(f"{marker}  reverse-blend.pt\n")
        artifact = tmp_path / "terrain-reverse-bundle.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(
                output,
                arcname=output.name,
                filter=lambda info: (
                    None
                    if (info.isdir() and Path(info.name).name == "assets")
                    or (info.name.endswith(".mp4") and rendered[Path(info.name).stem] != "rendered")
                    else info
                ),
            )
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
